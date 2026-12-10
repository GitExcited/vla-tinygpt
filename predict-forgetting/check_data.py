"""Sanity checks on a data folder built by prep.py: sizes, a decoded sample, and the built-in equalities of the derived sets."""
import glob, json, os, sys
import numpy as np
from transformers import AutoTokenizer

d = sys.argv[1] if len(sys.argv) > 1 else "data"
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
names = sorted(os.path.basename(f)[:-10] for f in glob.glob(f"{d}/*_meta.json"))
for n in names:
    tr, ev = np.load(f"{d}/{n}_train.npy", mmap_mode="r"), np.load(f"{d}/{n}_eval.npy")
    m = json.load(open(f"{d}/{n}_meta.json"))
    sample = tok.decode([int(i) for i in tr[2048:2088]]).replace("\n", "\\n")
    print(f"{n:13s} train {len(tr):>9d} eval {ev.shape} bytes/token {m['bytes_per_token_eval']:.2f} max id {int(tr[:200000].max())} | {sample[:110]}")
if "pile" in names:
    c = np.load(f"{d}/pile_counts.npy")
    pe = np.load(f"{d}/pile_eval.npy")
    for n in ["pile_shuf", "pile_local", "pile_rev"]:
        if n in names:
            same_counts = bool((np.load(f"{d}/{n}_counts.npy") == c).all())
            same_eval = bool((np.sort(np.load(f"{d}/{n}_eval.npy"), axis=1) == np.sort(pe, axis=1)).all())
            moved = float((np.load(f"{d}/{n}_eval.npy") != pe).mean())
            print(f"CHECK {n}: token counts identical to the control {same_counts}; eval chunks hold the same tokens {same_eval}; positions changed {moved:.2f}")
    if "random" in names:
        rt, re_ = np.load(f"{d}/random_train.npy", mmap_mode="r"), np.load(f"{d}/random_eval.npy")
        k = re_.size
        print(f"CHECK random: eval chunks differ from the first train chunks {bool((np.asarray(rt[:k]) != re_.reshape(-1)).mean() > 0.99)}")
    if "pile_cipher" in names:
        cc = np.load(f"{d}/pile_cipher_counts.npy")
        print(f"CHECK pile_cipher: sorted counts identical {bool((np.sort(cc) == np.sort(c)).all())}; counts identical {bool((cc == c).all())} (should be False)")
