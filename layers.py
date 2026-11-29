"""Where is the forgetting, and is relearning a return trip? (layer-by-layer, no training)

Needs runs made with --set save_stage1=1 (and, for part 3, relearn_snapshots=...). For every
seed and arm with a stage-1 checkpoint (A and C), using the stage-2 depth the relearning
snapshots were taken from (else the last depth):

  1. restore one part: the end-of-stage-2 model with ONE part put back to its end-of-stage-1
     weights. A big drop in story loss = that part holds the forgetting.
  2. keep one part: the end-of-stage-1 model with ONE part given its stage-2 weights.
     A big rise in story loss = that part's stage-2 change alone causes forgetting.
  3. stage-2 movement: how far each part has moved from its stage-1 weights at each depth
     (relative distance ||w_d - w_1|| / ||w_1||).
  4. return in stage 3: does relearning move each part back toward its stage-1 weights?
     back = projection of (w_t - w_0) on (w_1 - w_0), as a fraction of ||w_1 - w_0||
     (0 = no return, 1 = all the way back), and dist = ||w_t - w_1|| / ||w_0 - w_1||.
     For arm A, w_1 holds stories; for arm C, w_1 holds Wikipedia, so C is the control:
     its stage-3 training has no story weights to return to.

Parts: tok (token table), pos (positions), block0..blockN-1, ln_f, head (output table).
Writes layers.json and layers.md into the results folder.

usage: python layers.py results/<tag> [--ckpt-dir checkpoints]
"""
import argparse, glob, json, os
from dataclasses import fields

import torch

from vla import (Config, load_real_data, load_smoke_data, to_chunks, TinyGPT, eval_loss,
                 stage12_key, stage2_depths, log)


def part_of(name: str) -> str:
    if name.startswith("blocks."):
        return "block" + name.split(".")[1]
    return name.split(".")[0]          # tok, pos, ln_f, head


def parts_in(state) -> list:
    seen = []
    for k in state:
        p = part_of(k)
        if p not in seen:
            seen.append(p)
    return seen


def mix(base, other, part):
    """Copy of `base` with every tensor of `part` taken from `other`."""
    return {k: (other[k] if part_of(k) == part else v) for k, v in base.items()}


def flat(state, part):
    return torch.cat([v.float().flatten() for k, v in state.items() if part_of(k) == part])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("--ckpt-dir", default="checkpoints")
    args = p.parse_args()
    tag = os.path.basename(os.path.normpath(args.folder))

    known = {f.name for f in fields(Config)}
    report, lines = {}, [f"# Layer analysis: {tag}", ""]
    data_cache, chunks, vocab = None, None, None

    for path in sorted(glob.glob(os.path.join(args.folder, "seed*_arm*.json"))):
        with open(path) as f:
            run = json.load(f)
        arm, seed = run["arm"], run["seed"]
        if arm not in ("A", "C"):
            continue
        cfg = Config(**{k: v for k, v in run["config"].items() if k in known})
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = os.path.join(args.ckpt_dir, f"seed{seed}_arm{arm}_{stage12_key(cfg)}.pt")
        if not os.path.exists(ckpt):
            log(f"seed {seed} arm {arm}: no checkpoint {ckpt}, skipped")
            continue
        saved = torch.load(ckpt, map_location="cpu")
        if "stage1" not in saved:
            log(f"seed {seed} arm {arm}: checkpoint has no stage-1 weights (run with save_stage1=1), skipped")
            continue

        key = (cfg.smoke, cfg.code_source, cfg.strip_comments, cfg.pretrain_steps, cfg.orth_steps,
               cfg.relearn_tokens, cfg.val_tokens, cfg.block_size, cfg.batch_size)
        if key != data_cache:
            data, vocab = load_smoke_data(cfg) if cfg.smoke else load_real_data(cfg)
            chunks = {k: to_chunks(data[k], cfg.block_size) for k in ("pre_val", "orth_val")}
            data_cache = key

        depths = stage2_depths(cfg)
        depth = cfg.relearn_snapshot_depth or depths[-1]
        s1, s2 = saved["stage1"], saved["depths"][depth]
        model = TinyGPT(cfg, vocab).to(cfg.device)

        def score(state):
            model.load_state_dict(state)
            return {"story": eval_loss(model, chunks["pre_val"], cfg),
                    "code": eval_loss(model, chunks["orth_val"], cfg)}

        parts = parts_in(s1)
        r = {"depth": depth, "after_stage1": score(s1), "after_stage2": score(s2),
             "restore_one": {}, "keep_one": {}, "stage2_move": {}, "stage3_return": {}}
        for part in parts:
            r["restore_one"][part] = score(mix(s2, s1, part))
            r["keep_one"][part] = score(mix(s1, s2, part))
        for d in depths:
            r["stage2_move"][str(d)] = {part: (flat(saved["depths"][d], part) - flat(s1, part)).norm().item()
                                        / flat(s1, part).norm().item() for part in parts}

        snap_path = os.path.join(args.ckpt_dir, f"{tag}_seed{seed}_arm{arm}_relearn_d{depth}.pt")
        if os.path.exists(snap_path):
            snaps = torch.load(snap_path, map_location="cpu")["steps"]
            for t in sorted(snaps):
                row = {}
                for part in parts + ["all"]:
                    sel = parts if part == "all" else [part]
                    w1 = torch.cat([flat(s1, q) for q in sel])
                    w0 = torch.cat([flat(s2, q) for q in sel])
                    wt = torch.cat([flat(snaps[t], q) for q in sel])
                    home = w1 - w0
                    row[part] = {"back": (torch.dot(wt - w0, home) / home.dot(home)).item(),
                                 "dist": (wt - w1).norm().item() / home.norm().item()}
                r["stage3_return"][str(t)] = row
        else:
            log(f"seed {seed} arm {arm}: no relearning snapshots ({snap_path}); part 4 skipped")
        report[f"seed{seed}_arm{arm}"] = r
        del saved, model

        # ---- markdown
        b1, b2 = r["after_stage1"], r["after_stage2"]
        lines += [f"## seed {seed}, arm {arm} (stage 3 from stage-2 step {depth})", "",
                  f"Story loss after stage 1 {b1['story']:.3f}, after stage 2 {b2['story']:.3f}. "
                  f"Code loss after stage 1 {b1['code']:.3f}, after stage 2 {b2['code']:.3f}.", "",
                  "| part | restore one: story | restore one: code | keep one: story | keep one: code |"
                  + " move at last depth |",
                  "|---|---|---|---|---|---|"]
        last = str(depths[-1])
        for part in parts:
            ro, ko = r["restore_one"][part], r["keep_one"][part]
            lines.append(f"| {part} | {ro['story']:.3f} ({ro['story'] - b2['story']:+.3f}) | {ro['code']:.3f} | "
                         f"{ko['story']:.3f} ({ko['story'] - b1['story']:+.3f}) | {ko['code']:.3f} | "
                         f"{r['stage2_move'][last][part]:.3f} |")
        if r["stage3_return"]:
            steps = sorted(r["stage3_return"], key=int)
            lines += ["", "Return in stage 3 (back: 0 = none, 1 = all the way to the stage-1 weights):", "",
                      "| part | " + " | ".join(f"step {t}" for t in steps) + " |",
                      "|---|" + "---|" * len(steps)]
            for part in parts + ["all"]:
                lines.append(f"| {part} | " + " | ".join(
                    f"{r['stage3_return'][t][part]['back']:+.3f}" for t in steps) + " |")
        lines.append("")

    if not report:
        raise SystemExit("nothing analysed: no A/C runs with stage-1 checkpoints in " + args.folder)
    with open(os.path.join(args.folder, "layers.json"), "w") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(args.folder, "layers.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
