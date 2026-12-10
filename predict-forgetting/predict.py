"""Can a signal predict the AMOUNT of forgetting on datasets it was not fitted on?

usage: predict.py <signals dir> <results dir> [--out predict.md]

For each signal: fit  log(rise in Pile loss) = a + b * signal  on some datasets, predict the others, and report how
far off the predicted amount is, as a factor (1.0 = exact; 2.0 = off by a factor of two, either way).
Two ways of holding out:
  - one dataset at a time;
  - one whole group at a time (all languages, all Pile subsets, ...), which is the harder and more honest test.
Baseline: predict the average log rise of the fitting datasets, using no signal.
The rise is not reduced by the control's here, because a logarithm needs it positive; the control is left out.
"""
import argparse, glob, json, os, sys
import numpy as np
from analyze import load_runs, GROUPS, BUILT

SIGNALS = ["vocab_deficiency", "unigram_js_bits", "bytes_per_token_new", "start_loss_bpb", "entropy_nats_tok",
           "act_dist_embed", "act_dist_mid", "act_dist_last", "grad_norm_new", "grad_cos", "sign_step_old_change"]
LOGGED = {"act_dist_embed", "act_dist_mid", "act_dist_last", "grad_norm_new"}       # positive and spread over decades
PAIRS = [("vocab_deficiency", "grad_cos"), ("vocab_deficiency", "sign_step_old_change"), ("grad_norm_new", "grad_cos"),
         ("act_dist_mid", "sign_step_old_change")]
TRIALS = [6, 25, 62]


def fit_predict(Xa, ya, Xb):
    A = np.column_stack([np.ones(len(Xa)), Xa])
    w, *_ = np.linalg.lstsq(A, ya, rcond=None)
    return np.column_stack([np.ones(len(Xb)), Xb]) @ w


def held_out(X, y, folds):
    """Prediction for every dataset from a fit that did not see its fold."""
    pred = np.full(len(y), np.nan)
    for f in sorted(set(folds)):
        te = np.array([g == f for g in folds])
        if X is None:
            pred[te] = y[~te].mean()
        else:
            pred[te] = fit_predict(X[~te], y[~te], X[te])
    return pred


def score(pred, y):
    err = np.abs(pred - y)
    return float(np.exp(np.median(err))), float(np.exp(np.percentile(err, 90)))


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
    runs, _ = load_runs(a.results)
    group_of = {n: g for g, ns in GROUPS.items() for n in ns}

    for setting, by in runs.items():
        last = max(next(iter(by[a.control].values())))
        rise = lambda n, s=last: float(np.mean([p[s]["old_bpb"] - p[0]["old_bpb"] for p in by[n].values()]))
        names = sorted(n for n in by if n != a.control and n in sig)
        y = np.log(np.array([rise(n) for n in names]))
        feats = {}
        for k in SIGNALS:
            v = np.array([sig[n][k] for n in names], dtype=float)
            feats[k] = np.log(v) if k in LOGGED else v
        for k1, k2 in PAIRS:
            feats[f"{k1} + {k2}"] = np.column_stack([feats[k1], feats[k2]])
        for s in TRIALS:                                          # a short trial run, extended by the same kind of fit
            feats[f"trial of {s} steps"] = np.arcsinh(np.array([rise(n, s) for n in names]) / 0.005)
        sets = {"all": list(range(len(names))), "real text only": [i for i, n in enumerate(names) if n not in BUILT]}
        P(f"## {setting}\n")
        P(f"Rise in Pile loss across the {len(names)} datasets: {np.exp(y.min()):.4f} to {np.exp(y.max()):.3f} bits per byte "
          f"(a factor of {np.exp(y.max() - y.min()):.0f}).\n")
        P("Typical error of the predicted amount, as a factor (median; in brackets the factor that 9 in 10 predictions stay within).\n")
        P("| Predictor | " + " | ".join(f"{s}: one dataset held out | {s}: one group held out" for s in sets) + " |")
        P("|---|" + "---|" * (2 * len(sets)))
        for label, X in [("no signal (average of the others)", None)] + list(feats.items()):
            cells = []
            for idx in sets.values():
                yy = y[idx]
                XX = None if X is None else (X[idx] if X.ndim == 1 else X[idx, :])
                for folds in (list(range(len(idx))), [group_of[names[i]] for i in idx]):
                    m, p90 = score(held_out(XX, yy, folds), yy)
                    cells.append(f"{m:.2f} ({p90:.1f})")
            P(f"| {label} | " + " | ".join(cells) + " |")
        P("")


if __name__ == "__main__":
    main()
