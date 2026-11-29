"""Tokenizer check: how the GPT-2 tokenizer treats each dataset, and how much stories and
code share at the token level (no training).

For every cached dataset file (data_cache/real_*.npz) it reports, per dataset:
  - characters per token (on a sample)        -- how much text one training step covers
  - distinct tokens used
and, between the stories (pre_A) and each other stage's data (pre_C = Wikipedia, orth = code):
  - share of story token TYPES that also occur in that data
  - share of story token OCCURRENCES whose token occurs in that data at least 1 / 10 / 100 times.
    If this is low for code, stage 2 rarely trains the story words' embeddings at all,
    which by itself would protect part of what A learned.

usage: python tokstats.py [data_cache/real_*.npz ...]
"""
import glob, json, os, sys

import numpy as np


def main():
    paths = sys.argv[1:] or sorted(glob.glob("data_cache/real_*.npz"))
    if not paths:
        raise SystemExit("no data_cache/real_*.npz; run  python vla.py --preset v2 --prepare-only  first")
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    out, lines = {}, ["# Tokenizer check", ""]
    for path in paths:
        d = np.load(path)
        name = os.path.basename(path)
        res = {"datasets": {}, "story_overlap": {}}
        lines += [f"## {name}", "", "| data | chars per token | distinct tokens | tokens |", "|---|---|---|---|"]
        for key, label in (("pre_A", "stories"), ("pre_C", "Wikipedia"), ("orth", "code")):
            toks = d[key]
            sample = toks[:2_000_000]
            cpt = len(enc.decode(sample.tolist())) / len(sample)
            res["datasets"][label] = {"chars_per_token": cpt, "distinct": int(len(np.unique(toks))),
                                      "tokens": int(len(toks))}
            lines.append(f"| {label} | {cpt:.2f} | {res['datasets'][label]['distinct']:,} | {len(toks):,} |")
        story_counts = np.bincount(d["pre_A"], minlength=enc.n_vocab)
        story_types = story_counts > 0
        lines += ["", "| stories vs | token types shared | occurrences with token seen >=1 | >=10 | >=100 |",
                  "|---|---|---|---|---|"]
        for key, label in (("pre_C", "Wikipedia"), ("orth", "code")):
            other = np.bincount(d[key], minlength=enc.n_vocab)
            row = {"types_shared": float((story_types & (other > 0)).sum() / story_types.sum())}
            for k in (1, 10, 100):
                row[f"occ_ge{k}"] = float(story_counts[other >= k].sum() / story_counts.sum())
            res["story_overlap"][label] = row
            lines.append(f"| {label} | {row['types_shared']:.3f} | {row['occ_ge1']:.3f} | "
                         f"{row['occ_ge10']:.3f} | {row['occ_ge100']:.3f} |")
        lines.append("")
        out[name] = res
    os.makedirs("results", exist_ok=True)
    with open("results/tokstats.json", "w") as f:
        json.dump(out, f, indent=1)
    with open("results/tokstats.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
