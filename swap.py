"""Two clocks? Put old parts back at EVERY stage-2 depth (no training).

For each A/C run with a stage-1 checkpoint (save_stage1=1), at every saved stage-2 depth,
take the forgotten model and put back the end-of-stage-1 weights of:
  head    the output head only
  edges   both ends: token table, position table, final norm, output head
  middle  all transformer blocks (the ends keep their stage-2 weights)
  + every single part on its own
and score the story test (and code test). Recovery = share of the story forgetting undone:
  (story_forgotten - story_swapped) / (story_forgotten - story_stage1)
1 = back to the stage-1 level, 0 = no help. If the knowledge sits intact in the middle and only
the ends were re-wired, putting the ends back recovers a lot; once the middle itself has eroded,
it stops working. Arm C (Wikipedia, never knew stories) is the control.

usage: python swap.py results/long_wd results/long_nowd --ckpt-dir ../vla-tinygpt/checkpoints
           [--data-dir ...]
Writes swap.json and swap.md into each results folder.
"""
import argparse, glob, json, os
from dataclasses import fields, replace

import torch

from vla import Config, load_real_data, load_smoke_data, to_chunks, TinyGPT, eval_loss, stage12_key, log
from layers import part_of, parts_in


def mix_parts(base, other, parts):
    return {k: (other[k] if part_of(k) in parts else v) for k, v in base.items()}


def middle_off(state):
    """Every block's output projections (attention proj and the MLP's last layer) set to zero, so
    each block adds nothing to the residual stream: the model is just tok+pos -> ln_f -> head."""
    out = dict(state)
    for k, v in state.items():
        if k.startswith("blocks.") and (".proj." in k or ".mlp.2." in k):
            out[k] = torch.zeros_like(v)
    return out


CMID = "edges, C's middle"


def cmid_note(row):
    return f" | edges on C's middle {row['swap'][CMID]['story']:.2f}" if CMID in row["swap"] else ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+")
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--mem-frac", type=float, default=None)
    p.add_argument("--seeds", type=int, nargs="*", default=None,
                   help="only these seeds; output then goes to swap_seed<...>.json/.md")
    args = p.parse_args()
    out_name = "swap" + ("_seed" + "-".join(map(str, args.seeds)) if args.seeds else "")
    if torch.cuda.is_available() and args.mem_frac:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    known = {f.name for f in fields(Config)}
    data_key, chunks, vocab = None, None, None

    for folder in args.folders:
        tag = os.path.basename(os.path.normpath(folder))
        report, lines = {}, [f"# Swap old parts back at every depth: {tag}", "",
                             "Recovery = share of the story forgetting undone by putting that part's stage-1 weights back "
                             "(1 = all the way back, 0 = no help). Story loss in brackets.", ""]
        for path in sorted(glob.glob(os.path.join(folder, "seed*_arm*.json"))):
            run = json.load(open(path))
            arm, seed = run["arm"], run["seed"]
            if arm not in ("A", "C") or (args.seeds and seed not in args.seeds):
                continue
            cfg = Config(**{k: v for k, v in run["config"].items() if k in known})
            cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
            ckpt = os.path.join(args.ckpt_dir, f"seed{seed}_arm{arm}_{stage12_key(cfg)}.pt")
            if not os.path.exists(ckpt):
                log(f"{tag} seed {seed} arm {arm}: no checkpoint {ckpt}, skipped")
                continue
            saved = torch.load(ckpt, map_location="cpu")
            if "stage1" not in saved:
                log(f"{tag} seed {seed} arm {arm}: no stage-1 weights, skipped")
                continue
            dcfg = replace(cfg, data_dir=args.data_dir) if args.data_dir else cfg
            key = (cfg.smoke, cfg.code_source, cfg.orth_config, cfg.strip_comments, cfg.pretrain_steps, cfg.orth_steps,
                   cfg.relearn_tokens, cfg.val_tokens, cfg.block_size, cfg.batch_size)
            if key != data_key:
                data, vocab = load_smoke_data(dcfg) if cfg.smoke else load_real_data(dcfg)
                chunks = {k: to_chunks(data[k], cfg.block_size) for k in ("pre_val", "orth_val")}
                data_key = key
            model = TinyGPT(cfg, vocab).to(cfg.device)

            def score(state):
                model.load_state_dict(state)
                return {"story": eval_loss(model, chunks["pre_val"], cfg),
                        "code": eval_loss(model, chunks["orth_val"], cfg)}

            s1 = saved["stage1"]
            parts = parts_in(s1)
            blocks = [q for q in parts if q.startswith("block")]
            groups = {"head": ["head"], "edges": ["tok", "pos", "ln_f", "head"], "middle": blocks}
            groups.update({q: [q] for q in parts if q not in groups})
            # arm A only: C's run with the same seed and settings, for the "A's old edges on C's middle"
            # control (a middle trained just as long on code, that never knew stories)
            other = None
            if arm == "A":
                ckpt_c = os.path.join(args.ckpt_dir, f"seed{seed}_armC_{stage12_key(cfg)}.pt")
                if os.path.exists(ckpt_c):
                    other = torch.load(ckpt_c, map_location="cpu")["depths"]
                else:
                    log(f"{tag} seed {seed}: no arm-C checkpoint, C-middle control skipped")
            base = score(s1)
            r = {"stage1": base, "stage1_middle_off": score(middle_off(s1)), "depths": {}}
            for depth in sorted(saved["depths"]):
                s2 = saved["depths"][depth]
                f2 = score(s2)
                row = {"forgotten": f2, "swap": {}}
                variants = {g: mix_parts(s2, s1, set(members)) for g, members in groups.items()}
                # control: old edges with the middle switched off -- what the old ends do on their own
                variants["edges, middle off"] = middle_off(variants["edges"])
                variants["middle off"] = middle_off(s2)
                if other is not None and depth in other:
                    variants[CMID] = mix_parts(variants["edges"], other[depth], set(blocks))
                    # which block carries it: A's old edges + A's middle, with ONE block taken from C
                    for b in blocks:
                        variants[f"edges, C's {b}"] = mix_parts(variants["edges"], other[depth], {b})
                for g, state in variants.items():
                    sw = score(state)
                    span = f2["story"] - base["story"]
                    sw["recovery"] = (f2["story"] - sw["story"]) / span if abs(span) > 1e-6 else float("nan")
                    row["swap"][g] = sw
                r["depths"][str(depth)] = row
                log(f"{tag} seed {seed} arm {arm} depth {depth}: story {f2['story']:.2f} | head "
                    f"{row['swap']['head']['recovery']:.2f} edges {row['swap']['edges']['recovery']:.2f} "
                    f"middle {row['swap']['middle']['recovery']:.2f} | edges+middle off "
                    f"{row['swap']['edges, middle off']['story']:.2f} (stage-1 model, middle off: "
                    f"{r['stage1_middle_off']['story']:.2f})"
                    + cmid_note(row))
            report[f"seed{seed}_arm{arm}"] = r
            del saved, model, other

            ds = sorted(r["depths"], key=int)
            lines += [f"## seed {seed}, arm {arm} (stage-1 story loss {base['story']:.2f}; "
                      f"stage-1 model with the middle off {r['stage1_middle_off']['story']:.2f})", "",
                      "| put back | " + " | ".join(f"{d} steps" for d in ds) + " |",
                      "|---|" + "---|" * len(ds),
                      "| (nothing: forgotten model) | " + " | ".join(
                          f"({r['depths'][d]['forgotten']['story']:.2f})" for d in ds) + " |"]
            for g in r["depths"][ds[0]]["swap"]:
                lines.append(f"| {g} | " + " | ".join(
                    f"{r['depths'][d]['swap'][g]['recovery']:.2f} ({r['depths'][d]['swap'][g]['story']:.2f})"
                    for d in ds) + " |")
            lines.append("")

        if report:
            json.dump(report, open(os.path.join(folder, out_name + ".json"), "w"), indent=1)
            open(os.path.join(folder, out_name + ".md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
            print("\n".join(lines))


if __name__ == "__main__":
    main()
