"""Measure cheap signals for each new dataset before any training. No weights change.

Data only:      vocabulary deficiency, unigram distance.
Forward passes: starting loss, prediction entropy, loss on the hardest 20% of tokens (Min-K),
                distance between the model's activations on new and old text, per layer
                (layer 0 is the input embeddings).
Backward passes: gradients averaged over many batches: size, angle to the old-data gradient
                (whole model and per layer), predicted first-step change in old loss.

Old-data reference for gradients and activations: the last 512 chunks of the control's train
stream (Pile training shards), not the 600 test documents that forgetting is measured on. No
dataset's own sample is drawn from its last 512 chunks, so the control does not overlap it. The angle to the
gradient on those test documents is recorded too, as `*_test`.
"""
import argparse, glob, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from run import load_old, old_batch, group_of, LN2


def sample_chunks(path, n, ctx, seed, hold=0):
    """n random chunks of a train stream, never from its last `hold` chunks."""
    tr = np.load(path, mmap_mode="r")
    idx = np.sort(np.random.default_rng(seed).choice(len(tr) // ctx - hold, n, replace=False))
    return np.stack([tr[i * ctx:(i + 1) * ctx] for i in idx]).astype(np.int64)


def grad_sum(model, batches):
    """Sum of per-token loss gradients over the batches, and the token count."""
    model.zero_grad(set_to_none=True)
    ntok = 0
    for x, m in batches:
        l = F.cross_entropy(model(x[:, :-1]).logits.transpose(1, 2), x[:, 1:], reduction="none")
        if m is not None:
            l = l * m
            ntok += int(m.sum().item())
        else:
            ntok += l.numel()
        l.sum().backward()
    g = torch.cat([p.grad.flatten() for p in model.parameters()])
    model.zero_grad(set_to_none=True)
    return g, ntok


def chunk_batches(X, dev, bs):
    for i in range(0, len(X), bs):
        yield torch.from_numpy(X[i:i + bs]).to(dev), None


def doc_batches(docs, dev, bs):
    for i in range(0, len(docs), bs):
        yield old_batch(docs[i:i + bs], dev)


def halves(model, make, items):
    """Mean gradient over all items, plus the cosine between the two halves (how noisy the estimate is).

    The halves are the first and the second half, not alternating items: neighbouring chunks of a stream come from
    the same documents, and alternating would put each document in both halves and overstate the agreement.
    """
    h = len(items) // 2
    (ga, na), (gb, nb) = grad_sum(model, make(items[:h])), grad_sum(model, make(items[h:]))
    rel = F.cosine_similarity(ga, gb, dim=0).item()
    return (ga + gb) / (na + nb), rel


@torch.no_grad()
def hidden_stats(model, X, dev, bs=8):
    s = o = None
    n = 0
    for i in range(0, len(X), bs):
        hs = model(torch.from_numpy(X[i:i + bs]).to(dev), output_hidden_states=True).hidden_states
        if s is None:
            s = [torch.zeros(h.shape[-1], dtype=torch.float64, device=dev) for h in hs]
            o = [torch.zeros(h.shape[-1], h.shape[-1], dtype=torch.float64, device=dev) for h in hs]
        for k, h in enumerate(hs):
            h = h.reshape(-1, h.shape[-1]).double()
            s[k] += h.sum(0)
            o[k] += h.T @ h
        n += hs[0].shape[0] * hs[0].shape[1]
    mu = [v / n for v in s]
    cov = [o[k] / n - torch.outer(mu[k], mu[k]) for k in range(len(mu))]
    return mu, cov


def frechet(m1, c1, m2, c2):
    e, v = torch.linalg.eigh(c1)
    r = (v * e.clamp(min=0).sqrt()) @ v.T
    cross = torch.linalg.eigvalsh(r @ c2 @ r).clamp(min=0).sqrt().sum()
    return (((m1 - m2) ** 2).sum() + c1.trace() + c2.trace() - 2 * cross).item()


@torch.no_grad()
def forward_stats(model, ev, ev_bytes, dev, bs=8):
    tot = ent = 0.0
    mink = []
    for i in range(0, len(ev), bs):
        x = torch.from_numpy(ev[i:i + bs].astype(np.int64)).to(dev)
        lp = F.log_softmax(model(x[:, :-1]).logits.float(), -1)
        nll = -lp.gather(-1, x[:, 1:, None]).squeeze(-1)
        tot += nll.sum().item()
        ent += -(lp.exp() * lp).sum(-1).sum().item()
        mink += nll.topk(int(0.2 * nll.shape[1]), dim=1).values.mean(1).tolist()
    ntok = ev.shape[0] * (ev.shape[1] - 1)
    nbytes = sum(ev_bytes) * (ev.shape[1] - 1) / ev.shape[1]
    return {"start_loss_bpb": tot / LN2 / nbytes, "start_loss_nats_tok": tot / ntok,
            "entropy_nats_tok": ent / ntok, "mink20_nats": float(np.mean(mink))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--names", default="pile,wiki_en,wiki_de,code,chess")
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--chunks", type=int, default=256, help="new-data chunks for the gradient")
    ap.add_argument("--act_chunks", type=int, default=64, help="new-data chunks for the activations")
    ap.add_argument("--ref_chunks", type=int, default=512, help="old-data reference: last chunks of the control's train stream")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="signals")
    a = ap.parse_args()
    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(dev).eval()
    layout, off = [], 0
    for n, p in model.named_parameters():
        layout.append((group_of(n), off, off + p.numel()))
        off += p.numel()
    groups = list(dict.fromkeys(g for g, _, _ in layout))

    span = {g: (min(s for gg, s, _ in layout if gg == g), max(e for gg, _, e in layout if gg == g)) for g in groups}
    assert sum(e - s for s, e in span.values()) == off, "parameter groups are not contiguous"

    def by_group(fn):
        return {g: fn(slice(*span[g])) for g in groups}

    docs, byts, subs = load_old(a.data)
    ptr = np.load(f"{a.data}/pile_train.npy", mmap_mode="r")                    # old-data reference: the control's last chunks
    n_all = len(ptr) // a.ctx
    old_ref = np.stack([ptr[i * a.ctx:(i + 1) * a.ctx] for i in range(n_all - a.ref_chunks, n_all)]).astype(np.int64)
    g_old, rel_old = halves(model, lambda it: chunk_batches(it, dev, a.bs), old_ref)
    g_test, rel_test = halves(model, lambda it: doc_batches(it, dev, a.bs), docs)
    mu_o, cov_o = hidden_stats(model, old_ref, dev)
    old_counts = np.bincount(np.concatenate(docs), minlength=model.config.vocab_size).astype(np.float64)
    ctl_counts = np.load(f"{a.data}/pile_counts.npy").astype(np.float64)[:len(old_counts)]   # the control's 42M tokens

    def js_bits(p, q):
        p, q = p / p.sum(), q / q.sum()
        mix = 0.5 * (p + q)
        return float(0.5 * sum((v[v > 0] * np.log2(v[v > 0] / mix[v > 0])).sum() for v in (p, q)))
    print(f"old reference done {time.time() - t0:.0f}s; split-half cosine: old chunks {rel_old:.3f}, old test docs {rel_test:.3f}", flush=True)

    names = sorted(os.path.basename(f)[:-10] for f in glob.glob(f"{a.data}/*_meta.json")) if a.names == "all" else a.names.split(",")
    for name in names:
        if os.path.exists(f"{a.out}/{name}.json"):               # a rerun after a timeout only fills the gaps
            print(f"{name}: already done", flush=True)
            continue
        meta = json.load(open(f"{a.data}/{name}_meta.json"))
        counts = np.load(f"{a.data}/{name}_counts.npy").astype(np.float64)
        sig = {"vocab_deficiency": float((old_counts * (counts[:len(old_counts)] * 40e6 / counts.sum() < 1000)).sum() / old_counts.sum()),
               "unigram_js_bits": js_bits(old_counts, counts[:len(old_counts)]),
               # same distance against the control's 42M tokens: no small-sample offset (the control itself reads 0)
               "unigram_js_bits_vs_control": js_bits(ctl_counts, counts[:len(old_counts)]),
               "bytes_per_token_new": meta["bytes_per_token_eval"]}
        sig.update(forward_stats(model, np.load(f"{a.data}/{name}_eval.npy"), meta["eval_bytes"], dev))

        X = sample_chunks(f"{a.data}/{name}_train.npy", a.chunks, a.ctx, a.seed, a.ref_chunks)
        mu_n, cov_n = hidden_stats(model, X[:a.act_chunks], dev)
        fd = [frechet(mu_n[k], cov_n[k], mu_o[k], cov_o[k]) / cov_o[k].trace().item() for k in range(len(mu_o))]
        sig["act_dist_by_layer"] = fd
        sig["act_dist_embed"], sig["act_dist_mid"], sig["act_dist_last"] = fd[0], fd[len(fd) // 2], fd[-1]

        g_new, rel_new = halves(model, lambda it: chunk_batches(it, dev, a.bs), X)
        cos = lambda u, v: F.cosine_similarity(u, v, dim=0).item()
        sig.update({
            "grad_norm_new": g_new.norm().item(), "grad_norm_old": g_old.norm().item(),
            "grad_split_half_cos_new": rel_new,
            "grad_cos": cos(g_new, g_old), "grad_cos_test": cos(g_new, g_test),
            "grad_dot": torch.dot(g_new, g_old).item(), "grad_dot_test": torch.dot(g_new, g_test).item(),
            "sign_step_old_change": -torch.dot(g_new.sign(), g_old).item(),      # old-loss change per unit lr, first Adam-like step
            "sign_step_old_change_test": -torch.dot(g_new.sign(), g_test).item(),
            "sign_step_new_change": -g_new.abs().sum().item(),
            "grad_cos_by_layer": by_group(lambda ix: cos(g_new[ix], g_old[ix])),
            "grad_norm_new_by_layer": by_group(lambda ix: g_new[ix].norm().item()),
        })
        json.dump(sig, open(f"{a.out}/{name}.json", "w"), indent=1)
        print(f"{name} done {time.time() - t0:.0f}s  " + "  ".join(
            f"{k}={sig[k]:.4g}" for k in ["start_loss_bpb", "act_dist_embed", "act_dist_last", "grad_cos", "grad_cos_test",
                                          "grad_split_half_cos_new", "sign_step_old_change"]), flush=True)
        del g_new
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
