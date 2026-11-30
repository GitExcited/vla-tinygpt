"""Compare runs at matched code skill instead of matched stage-2 steps.

Freezing parts of the model in stage 2 slows code learning, so "after 5000 code steps" means
less code learned. This lines every run up by its code loss at each stage-2 depth and gives
A's lead there (C minus A story loss after `--step` relearning steps on the fresh pile).

    python matched.py results/long_wd results/s4f_onlytop2 results/s4f_freezetop2 [--step 50]

Writes matched.md (and matched.png if matplotlib is available) into the first folder's parent
or --out. Reads the seed*_armA.json / seed*_armC.json files of each folder.
"""
import argparse, glob, json, os, sys


def load(folder):
    runs = {}
    for f in glob.glob(os.path.join(folder, "seed*_arm*.json")):
        d = json.load(open(f))
        runs.setdefault(d["seed"], {})[d["arm"]] = d
    return runs


def code_at(d, depth):
    """Code (orth_val) loss at stage-2 step `depth`."""
    for r in d["stages12"]:
        if r["stage"].startswith("2") and r["step"] == depth and r.get("orth_val") is not None:
            return r["orth_val"]
    return None


def story_at(d, depth, step):
    rows = d["relearn_by_depth"][str(depth)]["fresh"]
    for r in rows:
        if r["step"] == step:
            return r["pre_val"]
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+")
    p.add_argument("--step", type=int, default=50)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    out = a.out or os.path.dirname(os.path.abspath(a.folders[0]))
    lines = [f"# Matched code skill: A's lead (C - A story loss at relearn step {a.step})", "",
             "Each row is one stage-2 depth. Code loss = mean of A's and C's code test loss there.",
             "Compare runs at the same code loss, not the same step.", ""]
    series = {}
    for folder in a.folders:
        name = os.path.basename(os.path.normpath(folder))
        runs = load(folder)
        if not runs:
            print(f"{folder}: no results", file=sys.stderr)
            continue
        lines += [f"## {name}", "", "| seed | depth | code loss | A story | C story | C - A |", "|---|---|---|---|---|---|"]
        for seed in sorted(runs):
            arms = runs[seed]
            if "A" not in arms or "C" not in arms:
                continue
            for depth in sorted(int(k) for k in arms["A"]["relearn_by_depth"]):
                ca, cc = code_at(arms["A"], depth), code_at(arms["C"], depth)
                sa, sc = story_at(arms["A"], depth, a.step), story_at(arms["C"], depth, a.step)
                if None in (ca, cc, sa, sc):
                    continue
                code = (ca + cc) / 2
                lines.append(f"| {seed} | {depth} | {code:.2f} | {sa:.2f} | {sc:.2f} | {sc - sa:+.2f} |")
                series.setdefault(name, []).append((code, sc - sa))
        lines.append("")
    path = os.path.join(out, "matched.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"-> {path}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, pts in series.items():
            pts.sort()
            ax.plot([c for c, _ in pts], [g for _, g in pts], "o-", label=name, alpha=0.8)
        ax.axhline(0, color="gray", lw=0.8)
        ax.invert_xaxis()
        ax.set_xlabel("code test loss (more code learned ->)")
        ax.set_ylabel(f"A's lead at relearn step {a.step} (C - A)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "matched.png"), dpi=130)
    except Exception as e:
        print(f"(no plot: {e})", file=sys.stderr)


if __name__ == "__main__":
    main()
