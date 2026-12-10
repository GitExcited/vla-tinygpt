"""Final table for a batch: forgetting per dataset (mean over seeds, minus the control) against every before-training signal.

usage: analyze.py <signals dir> <results dir> [--control pile] [--out report.md]

Forgetting = Pile loss (bits per byte) at a step minus at step 0. Only complete runs are used.
Rank agreement = Spearman correlation across datasets; tied values share their average rank.
It is reported over all datasets, over the datasets that are real text (without the five built ones), and inside
each group, because a signal that only separates scrambled text from real text would still score well overall.
"""
import argparse, glob, json, os, sys
import numpy as np

GROUPS = {
    "second control": ["pile_unc"],
    "trained on (Pile subsets)": ["pile_cc", "pile_pmc", "pile_arxiv", "pile_github", "pile_freelaw", "pile_stackex", "pile_uspto", "pile_wiki"],
    "same field, newer or older": ["arxiv_new", "arxiv_old", "pubmed_new", "pubmed_old", "auslaw", "wiki_en", "code"],
    "same vocabulary, reordered": ["pile_shuf", "pile_local", "pile_rev"],
    "same structure, other vocabulary": ["pile_cipher"],
    "languages": ["wiki_de", "wiki_fr", "wiki_es", "wiki_ru", "wiki_zh", "wiki_ar"],
    "other English": ["tinystories", "cosmopedia", "recipes"],
    "not language": ["chess", "smiles", "arith", "random"],
}
BUILT = ["pile_shuf", "pile_local", "pile_rev", "pile_cipher", "random"]


def ranks(v):
    v = np.asarray(v, dtype=float)
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(len(v))
    for u in np.unique(v):
        r[v == u] = r[v == u].mean()
    return r


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def boot(x, y, n=2000, seed=0):
    """95% interval of the rank agreement when the datasets are resampled."""
    rng, x, y, out = np.random.default_rng(seed), np.asarray(x, float), np.asarray(y, float), []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        s = spearman(x[i], y[i])
        if s == s:
            out.append(s)
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if out else (float("nan"),) * 2


def load_runs(d):
    """setting -> dataset -> seed -> {step: row}; incomplete runs are listed, not used."""
    runs, bad = {}, []
    for f in sorted(glob.glob(f"{d}/*.jsonl")):
        rows = [json.loads(l) for l in open(f) if l.strip()]
        args = next((r["args"] for r in rows if "args" in r), None)
        pts = {r["step"]: r for r in rows if "old_bpb" in r}
        if not args or 0 not in pts or args["steps"] not in pts or any("error" in r for r in rows):
            bad.append(os.path.basename(f))
            continue
        key = f"lr {args['lr']:g}, warmup {args['warmup']}, batch {args['bs'] * args.get('accum', 1)}, {args['steps']} steps"
        runs.setdefault(key, {}).setdefault(args["name"], {})[args["seed"]] = pts
    return runs, bad


def fmt(x, p="+.3f"):
    return "n/a" if x != x else format(x, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("signals")
    ap.add_argument("results")
    ap.add_argument("--control", default="pile")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = open(a.out, "w", encoding="utf-8") if a.out else sys.stdout
    P = lambda *s: print(*s, file=out)
    sig = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(f"{a.signals}/*.json"))}
    runs, bad = load_runs(a.results)
    if bad:
        P(f"**Not used, incomplete or failed runs ({len(bad)}):** " + ", ".join(bad) + "\n")
    group_of = {n: g for g, ns in GROUPS.items() for n in ns}

    for setting, by in runs.items():
        if a.control not in by:
            P(f"## {setting}: no complete control run, skipped\n")
            continue
        steps = sorted(next(iter(by[a.control].values())))
        last = steps[-1]

        def rise(name, step, key="old_bpb"):
            """Mean and spread over seeds of the change from step 0, and the number of seeds."""
            v = [pts[step][key] - pts[0][key] for pts in by[name].values() if step in pts]
            return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"), len(v)

        ctl = {s: rise(a.control, s)[0] for s in steps}
        names = sorted((n for n in by if n != a.control), key=lambda n: rise(n, last)[0])
        net = {n: rise(n, last)[0] - ctl[last] for n in names}
        P(f"## {setting}\n")
        c = rise(a.control, last)
        P(f"Control (`{a.control}`): rise in Pile loss {c[0]:+.4f} bits per byte (spread over {c[2]} seeds {fmt(c[1], '.4f')}), "
          f"change in its own loss {rise(a.control, last, 'new_bpb')[0]:+.4f}.\n")
        P("| Dataset | Group | Rise in Pile loss | Spread over seeds | Seeds | Minus the control | Change in its own loss |")
        P("|---|---|---|---|---|---|---|")
        for n in names:
            m, sd, k = rise(n, last)
            P(f"| {n} | {group_of.get(n, '')} | {m:+.4f} | {fmt(sd, '.4f')} | {k} | {net[n]:+.4f} | {rise(n, last, 'new_bpb')[0]:+.3f} |")

        have = [n for n in names if n in sig]
        if len(have) < 3:
            P("\nFewer than three datasets have signals; no rank agreement.\n")
            continue
        subsets = {"all": have, "real text only": [n for n in have if n not in BUILT]}
        subsets.update({g: [n for n in ns if n in have] for g, ns in GROUPS.items() if len([n for n in ns if n in have]) >= 4})
        scal = [k for k, v in sig[have[0]].items() if not isinstance(v, (list, dict))]
        layered = [k for k, v in sig[have[0]].items() if isinstance(v, (list, dict))]

        P(f"\n### Rank agreement of each signal with forgetting at step {last}\n")
        P("Sign matters: a signal that falls as forgetting rises shows as negative. Intervals: datasets resampled 2,000 times.\n")
        P("| Signal | " + " | ".join(f"{s} ({len(v)})" for s, v in subsets.items()) + " | 95% interval, all |")
        P("|---|" + "---|" * (len(subsets) + 1))
        rows = [(k, lambda n, k=k: sig[n][k]) for k in scal]
        for k in layered:
            first = sig[have[0]][k]
            for s in (first.keys() if isinstance(first, dict) else range(len(first))):
                rows.append((f"{k}[{s}]", lambda n, k=k, s=s: sig[n][k][s]))
        for label, get in rows:
            cells = [fmt(spearman([get(n) for n in v], [net[n] for n in v]), "+.2f") for v in subsets.values()]
            lo, hi = boot([get(n) for n in have], [net[n] for n in have])
            P(f"| {label} | " + " | ".join(cells) + f" | {fmt(lo, '+.2f')} to {fmt(hi, '+.2f')} |")

        P(f"\n### Short trials: does the order of datasets at an early step match the order at step {last}?\n")
        P("| Step | " + " | ".join(f"{s} ({len(v)})" for s, v in subsets.items()) + " | Control's rise |")
        P("|---|" + "---|" * (len(subsets) + 1))
        for s in steps[1:]:
            early = {n: rise(n, s)[0] - ctl[s] for n in have}
            cells = [fmt(spearman([early[n] for n in v], [net[n] for n in v]), "+.2f") for v in subsets.values()]
            P(f"| {s} | " + " | ".join(cells) + f" | {ctl[s]:+.4f} |")
        P("")


if __name__ == "__main__":
    main()
