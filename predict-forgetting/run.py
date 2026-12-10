"""Continue training Pythia on one new dataset and track forgetting of the Pile.

Forgetting = rise in loss on held-out Pile documents, in bits per byte.
Also records cheap signals measured before any training step.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

EOS = 0
LN2 = math.log(2)


def load_old(d):
    z = np.load(f"{d}/old_eval.npz")
    lens, ids = z["lens"], z["ids"].astype(np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)])
    docs = [ids[offs[i]:offs[i + 1]] for i in range(len(lens))]
    return docs, z["bytes"].astype(np.float64), json.load(open(f"{d}/old_eval_subsets.json"))


def old_batch(docs, dev):
    L = max(len(x) for x in docs) + 1
    x = torch.zeros(len(docs), L, dtype=torch.long)          # pad with EOS; padded targets are masked out
    m = torch.zeros(len(docs), L - 1)
    for i, d in enumerate(docs):
        x[i, 1:len(d) + 1] = torch.from_numpy(d)
        m[i, :len(d)] = 1
    return x.to(dev), m.to(dev)


@torch.no_grad()
def eval_old(model, docs, byts, subs, dev, bs=16):
    model.eval()
    nll = np.zeros(len(docs))
    for i in range(0, len(docs), bs):
        x, m = old_batch(docs[i:i + bs], dev)
        lg = model(x[:, :-1]).logits.float()
        l = F.cross_entropy(lg.transpose(1, 2), x[:, 1:], reduction="none")
        nll[i:i + bs] = (l * m).sum(1).cpu().numpy()
    ntok = sum(len(d) for d in docs)
    by = {}
    for s in sorted(set(subs)):
        k = [j for j, t in enumerate(subs) if t == s]
        by[s] = float(nll[k].sum() / LN2 / byts[k].sum())
    return float(nll.sum() / LN2 / byts.sum()), float(nll.sum() / ntok), by


@torch.no_grad()
def eval_new(model, ev, ev_bytes, dev, bs=16):
    model.eval()
    tot = 0.0
    for i in range(0, len(ev), bs):
        x = torch.from_numpy(ev[i:i + bs].astype(np.int64)).to(dev)
        lg = model(x[:, :-1]).logits.float()
        tot += F.cross_entropy(lg.transpose(1, 2), x[:, 1:], reduction="sum").item()
    ntok = ev.shape[0] * (ev.shape[1] - 1)
    nbytes = sum(ev_bytes) * (ev.shape[1] - 1) / ev.shape[1]
    return tot / LN2 / nbytes, tot / ntok


def group_of(name):
    """Parameter name -> 'embed', 'L0'..'L11', or 'head' (final norm + output layer)."""
    if ".layers." in name:
        return "L" + name.split(".layers.")[1].split(".")[0]
    return "embed" if "embed_in" in name else "head"


def flat_grad(model, loss):
    model.zero_grad(set_to_none=True)
    loss.backward()
    g = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    model.zero_grad(set_to_none=True)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=0, help="linear learning-rate warmup steps")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per optimizer step (batch = bs x accum)")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--evals", default="0,1,2,5,10,20,50,100,200,500,1000,2000,3500,5000")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no_grad_signals", action="store_true",
                    help="skip the two single-batch gradients before training (signals.py measures them properly; "
                         "at 1.4B parameters they need tens of GB in full precision)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.name}_lr{a.lr:g}_w{a.warmup}_s{a.seed}" + (f"_b{a.bs * a.accum}" if a.accum > 1 else "")
    out = open(f"{a.out}/{tag}.jsonl", "w")

    docs, byts, subs = load_old(a.data)
    train = np.load(f"{a.data}/{a.name}_train.npy", mmap_mode="r")
    ev = np.load(f"{a.data}/{a.name}_eval.npy")
    meta = json.load(open(f"{a.data}/{a.name}_meta.json"))
    counts = np.load(f"{a.data}/{a.name}_counts.npy").astype(np.float64)

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(dev)
    init = torch.cat([p.detach().flatten() for p in model.parameters()]).clone()
    layout, off = [], 0
    for n, p in model.named_parameters():
        layout.append((group_of(n), off, off + p.numel()))
        off += p.numel()

    n_chunks = len(train) // a.ctx
    assert n_chunks >= a.steps * a.bs * a.accum, f"not enough data: {n_chunks} chunks for {a.steps * a.bs * a.accum}"
    order = np.random.permutation(n_chunks)

    def batch(i):
        idx = order[i * a.bs:(i + 1) * a.bs]
        x = np.stack([train[i * a.ctx:(i + 1) * a.ctx] for i in idx]).astype(np.int64)
        return torch.from_numpy(x).to(dev)

    # ---- signals before any training ----
    old_targets = np.concatenate(docs)
    old_counts = np.bincount(old_targets, minlength=len(counts)).astype(np.float64)
    scale = 40e6 / counts.sum()                               # token counts as if the new stream were 40M tokens
    p, q = old_counts / old_counts.sum(), counts / counts.sum()
    mix = 0.5 * (p + q)
    js = 0.5 * sum((v[v > 0] * np.log2(v[v > 0] / mix[v > 0])).sum() for v in (p, q))
    sig = {
        "vocab_deficiency": float((old_counts * (counts * scale < 1000)).sum() / old_counts.sum()),
        "unigram_js_bits": float(js),
        "bytes_per_token_new": meta["bytes_per_token_eval"],
    }
    if not a.no_grad_signals:
        model.train()
        x = batch(0)
        g_new = flat_grad(model, F.cross_entropy(model(x[:, :-1]).logits.transpose(1, 2), x[:, 1:]))
        xo, mo = old_batch(docs[:a.bs], dev)
        lo = (F.cross_entropy(model(xo[:, :-1]).logits.transpose(1, 2), xo[:, 1:], reduction="none") * mo).sum() / mo.sum()
        g_old = flat_grad(model, lo)
        sig.update({"grad_norm_new": g_new.norm().item(), "grad_norm_old": g_old.norm().item(),
                    "grad_cos_old_new": F.cosine_similarity(g_new, g_old, dim=0).item()})
        del g_new, g_old, x, xo, mo, lo
        torch.cuda.empty_cache()                              # the two full gradient vectors left ~10 GB reserved
    out.write(json.dumps({"signals": sig, "args": vars(a)}) + "\n")
    out.flush()

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / a.warmup) if a.warmup else 1.0)
    evals = sorted(int(s) for s in a.evals.split(",") if int(s) <= a.steps)
    t0, run_loss, run_n = time.time(), 0.0, 0

    def record(step):
        nonlocal run_loss, run_n
        ob, on, by = eval_old(model, docs, byts, subs, dev)
        nb, nn_ = eval_new(model, ev, meta["eval_bytes"], dev)
        sq = {}
        for (g, s, e), p in zip(layout, model.parameters()):      # one parameter at a time: no second copy of the model
            sq[g] = sq.get(g, 0.0) + (p.detach().flatten() - init[s:e]).double().pow(2).sum().item()
        row = {"step": step, "old_bpb": ob, "old_nats_tok": on, "new_bpb": nb, "new_nats_tok": nn_,
               "train_loss": run_loss / max(run_n, 1), "wdist": sum(sq.values()) ** 0.5,
               "wdist_by_layer": {g: v ** 0.5 for g, v in sq.items()},
               "sec": round(time.time() - t0, 1), "old_bpb_by_subset": by}
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(f"{tag} step {step:5d} old {ob:.4f} new {nb:.4f} train {row['train_loss']:.3f} {row['sec']:.0f}s", flush=True)
        run_loss, run_n = 0.0, 0

    for step in range(a.steps + 1):
        if step in evals:
            record(step)
        if step == a.steps:
            break
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for k in range(a.accum):                                  # batch = bs x accum, by gradient accumulation
            x = batch(step * a.accum + k)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                part = F.cross_entropy(model(x[:, :-1]).logits.transpose(1, 2).float(), x[:, 1:]) / a.accum
            part.backward()
            loss_sum += part.item()
        loss = torch.tensor(loss_sum)
        if not torch.isfinite(loss):
            out.write(json.dumps({"step": step, "error": "non-finite loss"}) + "\n")
            break
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += loss.item()
        run_n += 1
    print(f"{tag} peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    out.close()


if __name__ == "__main__":
    main()
