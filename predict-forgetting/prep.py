"""Build tokenized data for the predict-forgetting runs.

Old data: a random sample of documents from the Pile's held-out test split.
New data: one token stream per dataset (train part + held-out eval chunks).
Everything is tokenized with Pythia's tokenizer and saved under --out.

Two phases, for clusters whose compute nodes have no internet:
  prep.py --fetch ...     on a login node: downloads the files each dataset needs (no tokenizing)
  prep.py ...             anywhere, also with HF_HUB_OFFLINE=1: tokenizes from the local cache
"""
import argparse, gzip, io, json, os, random, subprocess, time
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download
from transformers import AutoTokenizer

EOS = 0
CTX = 1024
MANIFEST = {}                                  # repo|prefix -> file list, so the offline phase needs no listing
PILE = "monology/pile-uncopyrighted"
PILE_SHARDS = ["train/00.jsonl.zst", "train/01.jsonl.zst"]      # set from --pile_shards in main()


def zst_lines(path):
    proc = subprocess.Popen(["zstd", "-dc"], stdin=open(path, "rb"), stdout=subprocess.PIPE)   # stdin: zstd skips symlinked files
    try:
        yield from io.TextIOWrapper(proc.stdout, encoding="utf-8")
    finally:
        proc.kill()


def pile_test_docs(max_lines):
    p = hf_hub_download(PILE, "test.jsonl.zst", repo_type="dataset")
    for n, line in enumerate(zst_lines(p)):
        if max_lines and n >= max_lines:
            return
        d = json.loads(line)
        yield d["text"], (d.get("meta") or {}).get("pile_set_name", "?")


def repo_files(repo, prefix):
    key = f"{repo}|{prefix}"
    if key not in MANIFEST:
        MANIFEST[key] = sorted(f for f in list_repo_files(repo, repo_type="dataset") if f.startswith(prefix) and f.endswith(".parquet"))
    if not MANIFEST[key]:
        raise SystemExit(f"no parquet files under {repo}/{prefix}")
    return MANIFEST[key]


def parquet_texts(repo, files, col):
    for f in files:
        pf = pq.ParquetFile(hf_hub_download(repo, f, repo_type="dataset"))
        if col not in pf.schema_arrow.names:
            raise SystemExit(f"{repo}/{f}: no column {col!r}; columns are {pf.schema_arrow.names}")
        for rg in range(pf.num_row_groups):
            for x in pf.read_row_group(rg, columns=[col]).column(col).to_pylist():
                if x:
                    yield x


def src_pile():
    fs = repo_files("EleutherAI/the_pile_deduplicated", "data/")
    return parquet_texts("EleutherAI/the_pile_deduplicated", fs[800:804], "text")


def src_pile_unc():
    """Mixed Pile training text from the same copy as the old-data test documents (no books, subtitles or
    OpenWebText2). A second control: the first one (`pile`) is the full Pile. Reads the last shard first, so it
    shares little with the subset streams, which start at the first shard."""
    for shard in reversed(PILE_SHARDS):
        for line in zst_lines(hf_hub_download(PILE, shard, repo_type="dataset")):
            t = json.loads(line).get("text")
            if t:
                yield t


def src_wiki(lang):
    fs = repo_files("wikimedia/wikipedia", f"20231101.{lang}/")
    mid = len(fs) // 2
    return parquet_texts("wikimedia/wikipedia", fs[mid:] + fs[:mid], "text")


def src_code():
    p = hf_hub_download("codeparrot/codeparrot-clean-valid", "file-000000000054.json.gz", repo_type="dataset")
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line).get("content")
            if c:
                yield c


def src_chess():
    fs = repo_files("Lichess/standard-chess-games", "data/year=2023/month=06/")
    return parquet_texts("Lichess/standard-chess-games", fs, "movetext")


def src_parquet(repo, prefix, col):
    return parquet_texts(repo, repo_files(repo, prefix), col)


def src_arxiv(new):
    """arXiv abstracts by submission year: 2021 and later (after the Pile), or 2019 and earlier."""
    files = [f"{i:05d}_arxiv-abstracts.jsonl.gz" for i in range(4)]
    for f in (reversed(files) if new else files):
        with gzip.open(hf_hub_download("common-pile/arxiv_abstracts", f, repo_type="dataset"), "rt", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                y = int(d["created"][:4])
                if d.get("text") and ((y >= 2021) if new else (y <= 2019)):
                    yield d["text"].strip()


def src_pubmed(new):
    """English PubMed titles + abstracts by publication year: 2021 and later, or 2018 and earlier."""
    pf = pq.ParquetFile(hf_hub_download("UMCU/pubmedabstracts_2025", "PUBMED_title_abstracts_2025_baseline.parquet", repo_type="dataset"))
    rgs = list(range(pf.num_row_groups))
    for rg in (reversed(rgs) if new else rgs):
        for b in pf.iter_batches(batch_size=20_000, row_groups=[rg], columns=["text", "meta_pubdate_year", "meta_language"]):
            d = b.to_pydict()
            for x, y, lang in zip(d["text"], d["meta_pubdate_year"], d["meta_language"]):
                if not x or lang != "eng" or not str(y)[:4].isdigit():
                    continue
                y = int(str(y)[:4])
                if (y >= 2021) if new else (y <= 2018):
                    yield x


def src_auslaw():
    """Australian legislation and court decisions. Every 5th document, so that all sources in the file are covered."""
    p = hf_hub_download("isaacus/open-australian-legal-corpus", "corpus.jsonl", repo_type="dataset")
    with open(p, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % 5 == 0:
                t = json.loads(line).get("text")
                if t:
                    yield t


def src_smiles():
    block = []
    for s in src_parquet("hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC", "data/", "SMILES"):
        block.append(s)
        if len(block) == 100:
            yield "\n".join(block)
            block = []


def src_arith():
    """Generated sums, differences and products of integers up to five digits, 200 lines per document."""
    rng = random.Random(1)
    while True:
        lines = []
        for _ in range(200):
            x, y = rng.randrange(10 ** rng.randint(1, 5)), rng.randrange(10 ** rng.randint(1, 5))
            op = rng.choice("+-*")
            lines.append(f"{x} {op} {y} = {x + y if op == '+' else x - y if op == '-' else x * y}")
        yield "\n".join(lines)


SOURCES = {
    "pile": src_pile,                      # control: more of the old data (mixed Pile)
    "pile_unc": src_pile_unc,              # second control: mixed Pile without the copyrighted subsets
    # same field, newer than the Pile or not in it
    "wiki_en": lambda: src_wiki("en"),     # English Wikipedia, 2023 dump
    "code": src_code,                      # Python from GitHub
    "arxiv_new": lambda: src_arxiv(True),
    "arxiv_old": lambda: src_arxiv(False),
    "pubmed_new": lambda: src_pubmed(True),
    "pubmed_old": lambda: src_pubmed(False),
    "auslaw": src_auslaw,
    # other languages, Wikipedia 2023 dump
    "wiki_de": lambda: src_wiki("de"),
    "wiki_fr": lambda: src_wiki("fr"),
    "wiki_es": lambda: src_wiki("es"),
    "wiki_ru": lambda: src_wiki("ru"),
    "wiki_zh": lambda: src_wiki("zh"),
    "wiki_ar": lambda: src_wiki("ar"),
    # other English
    "tinystories": lambda: src_parquet("roneneldan/TinyStories", "data/train", "text"),
    "cosmopedia": lambda: src_parquet("HuggingFaceTB/cosmopedia", "data/stanford/", "text"),
    "recipes": lambda: src_parquet("corbt/all-recipes", "data/train", "input"),
    # not language
    "chess": src_chess,                    # Lichess game records, June 2023
    "smiles": src_smiles,                  # molecule strings from PubChem
    "arith": src_arith,                    # generated arithmetic
}

# text Pythia was trained on, by Pile subset (read from Pile training shards)
PILE_SUBSETS = {"pile_cc": "Pile-CC", "pile_pmc": "PubMed Central", "pile_arxiv": "ArXiv", "pile_github": "Github",
                "pile_freelaw": "FreeLaw", "pile_stackex": "StackExchange", "pile_uspto": "USPTO Backgrounds",
                "pile_wiki": "Wikipedia (en)"}

# built from the control's own token stream (needs `pile` first)
DERIVED = {"pile_shuf": 11,      # tokens shuffled inside each 1,024-token chunk: same token counts, no order
           "pile_local": 12,     # tokens shuffled inside windows of 8: same counts, local order broken
           "pile_rev": 13,       # each chunk backwards: same counts
           "pile_cipher": 14,    # every token id swapped through one fixed random mapping: same structure, other vocabulary
           "random": 15}         # uniform random tokens: nothing to learn

ALL = list(SOURCES) + list(PILE_SUBSETS) + list(DERIVED)


class Tokens:
    """Collects documents, tokenizes them in batches, and keeps the ids until `need` tokens are in."""

    def __init__(self, tok, need):
        self.tok, self.need, self.out, self.total, self.batch = tok, need, [], 0, []

    def add(self, text):
        self.batch.append(text[:200_000])
        if len(self.batch) == 256:
            self.flush()

    def flush(self):
        if self.batch:
            for ids in self.tok(self.batch)["input_ids"]:
                a = np.asarray(ids + [EOS], dtype=np.uint16)
                self.out.append(a)
                self.total += len(a)
            self.batch = []

    @property
    def full(self):
        return self.total >= self.need

    def stream(self, what):
        self.flush()
        s = np.concatenate(self.out) if self.out else np.zeros(0, dtype=np.uint16)
        if len(s) < self.need:
            raise SystemExit(f"{what}: source ran out, {len(s)} of {self.need} tokens")
        return s[:self.need]


def build_stream(tok, gen, n_tokens, what="source"):
    t = Tokens(tok, n_tokens)
    for text in gen:
        t.add(text)
        if t.full:
            break
    return t.stream(what)


def build_pile_subsets(tok, names, need, shards):
    """One pass over the Pile training shards, routing each document to its subset's stream."""
    col = {PILE_SUBSETS[n]: Tokens(tok, need) for n in names}
    for shard in shards:
        for line in zst_lines(hf_hub_download(PILE, shard, repo_type="dataset")):
            i = line.rfind('"pile_set_name"')
            t = col.get(line[i:].split('"')[3]) if i >= 0 else None
            if t is None or t.full:
                continue
            t.add(json.loads(line)["text"])
            if t.full and all(c.full for c in col.values()):
                break
        if all(c.full for c in col.values()):
            break
    return {n: col[PILE_SUBSETS[n]].stream(n) for n in names}


def derive(name, s, vocab, part=0):
    """Transform the control's token stream chunk by chunk (the tail shorter than one chunk is left as it is).

    `part` is 0 for the train stream and 1 for the eval chunks. It gives the two their own random numbers, so that
    the eval chunks of `random` are not a copy of its first train chunks. The cipher's mapping is the same for both.
    """
    rng = np.random.default_rng([DERIVED[name], 0 if name == "pile_cipher" else part])
    n = len(s) // CTX * CTX
    x, tail = s[:n].reshape(-1, CTX), s[n:]
    if name == "pile_shuf":
        x = rng.permuted(x, axis=1)
    elif name == "pile_local":
        x = rng.permuted(x.reshape(-1, 8), axis=1).reshape(-1, CTX)
    elif name == "pile_rev":
        x = x[:, ::-1]
    elif name == "pile_cipher":
        m = np.arange(50304, dtype=np.uint16)
        m[1:vocab] = rng.permutation(m[1:vocab])           # end-of-text (id 0) stays
        x, tail = m[x], m[tail]
    elif name == "random":
        x, tail = rng.integers(1, vocab, size=x.shape, dtype=np.uint16), rng.integers(1, vocab, size=tail.shape, dtype=np.uint16)
    return np.concatenate([x.reshape(-1), tail]).astype(np.uint16)


def nbytes(tok, ids):
    return len(tok.decode([int(i) for i in ids], skip_special_tokens=True).encode("utf-8"))


def save(out, name, tok, s, train_tokens, eval_chunks, ev_bytes=None, own_bpt=False):
    """`ev_bytes`: byte counts to divide the eval loss by (the control's, for the sets built from it).
    `own_bpt`: report bytes per token from this stream's own decoded text even when `ev_bytes` is given (the cipher:
    its loss is divided by the control's bytes, but as a data signal its tokens have their own lengths)."""
    train, ev = s[:train_tokens], s[train_tokens:].reshape(eval_chunks, CTX)
    np.save(f"{out}/{name}_train.npy", train)
    np.save(f"{out}/{name}_eval.npy", ev)
    np.save(f"{out}/{name}_counts.npy", np.bincount(train, minlength=50304))
    own = [nbytes(tok, c) for c in ev] if (own_bpt or not ev_bytes) else ev_bytes
    ev_bytes = ev_bytes or own
    json.dump({"name": name, "train_tokens": int(len(train)), "eval_bytes": ev_bytes,
               "bytes_per_token_eval": float(sum(own) / ev.size)}, open(f"{out}/{name}_meta.json", "w"))
    return sum(own) / ev.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--train_tokens", type=int, default=42_000_000)
    ap.add_argument("--eval_chunks", type=int, default=64)
    ap.add_argument("--old_docs", type=int, default=600)
    ap.add_argument("--old_scan", type=int, default=0, help="lines of the Pile test file to scan; 0 = all")
    ap.add_argument("--names", default="pile,wiki_en,wiki_de,code,chess", help="comma-separated, or 'all'")
    ap.add_argument("--pile_shards", default="train/00.jsonl.zst,train/01.jsonl.zst")
    ap.add_argument("--fetch", action="store_true", help="only download what the datasets need; tokenize nothing")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = ALL if a.names == "all" else a.names.split(",")
    bad = [n for n in names if n not in ALL]
    if bad:
        raise SystemExit(f"unknown datasets: {bad}")
    if any(n in DERIVED for n in names) and "pile" not in names and not os.path.exists(f"{a.out}/pile_meta.json"):
        names = ["pile"] + names
    names = sorted(names, key=lambda n: (n != "pile", n in DERIVED))          # control first, derived last
    mpath = f"{a.out}/manifest.json"
    if os.path.exists(mpath):
        MANIFEST.update(json.load(open(mpath)))
    need = a.train_tokens + a.eval_chunks * CTX
    shards = a.pile_shards.split(",")
    PILE_SHARDS[:] = shards
    t0 = time.time()
    failed = []

    if a.fetch:
        hf_hub_download(PILE, "test.jsonl.zst", repo_type="dataset")
        AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
        snapshot_download("EleutherAI/pythia-160m", allow_patterns=["*.json", "*.safetensors"])   # the model, for the offline jobs
        if any(n in PILE_SUBSETS for n in names):
            for s in shards:
                hf_hub_download(PILE, s, repo_type="dataset")
            print(f"pile shards fetched {time.time()-t0:.0f}s", flush=True)
        for name in names:
            if name not in SOURCES or name == "arith":
                continue
            try:
                chars, want = 0, need * 6                     # 6 characters per token is more than any dataset here uses
                for text in SOURCES[name]():
                    chars += min(len(text), 200_000)
                    if chars >= want:
                        break
                print(f"{name}: fetched, {chars/1e6:.0f}M characters read{'' if chars >= want else ' (SOURCE ENDED EARLY)'}, {time.time()-t0:.0f}s", flush=True)
            except (Exception, SystemExit) as e:
                failed.append(name)
                print(f"FAILED {name}: {e}", flush=True)
            json.dump(MANIFEST, open(mpath, "w"))
        print("fetch done" + (f"; failed: {failed}" if failed else ""), flush=True)
        return

    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    if not os.path.exists(f"{a.out}/old_eval.npz"):
        rng = random.Random(0)
        want, res, n = a.old_docs * 5, [], 0
        for item in pile_test_docs(a.old_scan):   # reservoir sample over the scanned lines
            n += 1
            if len(res) < want:
                res.append(item)
            else:
                j = rng.randrange(n)
                if j < want:
                    res[j] = item
        rng.shuffle(res)
        ids_l, sub_l, byt_l = [], [], []
        for text, sub in res:
            ids = tok(text[:200_000])["input_ids"][:CTX]
            if len(ids) < 128:
                continue
            ids_l.append(np.asarray(ids, dtype=np.uint16))
            sub_l.append(sub)
            byt_l.append(nbytes(tok, ids))
            if len(ids_l) == a.old_docs:
                break
        if not ids_l:
            raise SystemExit(f"no old documents read ({n} lines scanned)")
        lens = np.asarray([len(x) for x in ids_l])
        np.savez(f"{a.out}/old_eval.npz", ids=np.concatenate(ids_l), lens=lens, bytes=np.asarray(byt_l))
        json.dump(sub_l, open(f"{a.out}/old_eval_subsets.json", "w"))
        print(f"old_eval: {len(ids_l)} docs from {n} scanned, {int(lens.sum())} tokens, {time.time()-t0:.0f}s", flush=True)

    todo = [n for n in names if not os.path.exists(f"{a.out}/{n}_meta.json")]

    def done(name, bpt):
        print(f"{name}: {a.train_tokens} train tokens, {bpt:.2f} bytes/token, {time.time()-t0:.0f}s", flush=True)

    for name in [n for n in todo if n in SOURCES]:
        try:
            done(name, save(a.out, name, tok, build_stream(tok, SOURCES[name](), need, name), a.train_tokens, a.eval_chunks))
        except (Exception, SystemExit) as e:
            failed.append(name)
            print(f"FAILED {name}: {e}", flush=True)
        json.dump(MANIFEST, open(mpath, "w"))

    subs = [n for n in todo if n in PILE_SUBSETS]
    if subs:
        try:
            for name, s in build_pile_subsets(tok, subs, need, shards).items():
                done(name, save(a.out, name, tok, s, a.train_tokens, a.eval_chunks))
        except (Exception, SystemExit) as e:
            failed += subs
            print(f"FAILED Pile subsets {subs}: {e}", flush=True)

    der = [n for n in todo if n in DERIVED]
    if der and os.path.exists(f"{a.out}/pile_meta.json"):
        ptrain, pev = np.load(f"{a.out}/pile_train.npy"), np.load(f"{a.out}/pile_eval.npy").reshape(-1)
        pile_bytes = json.load(open(f"{a.out}/pile_meta.json"))["eval_bytes"]
        for name in der:
            # train and eval are transformed separately, chunk for chunk, so eval chunk i holds the tokens of the
            # control's eval chunk i; the reordered and re-mapped streams therefore keep the control's byte counts
            s = np.concatenate([derive(name, ptrain, len(tok), 0), derive(name, pev, len(tok), 1)])
            done(name, save(a.out, name, tok, s, len(ptrain), len(pev) // CTX, None if name == "random" else pile_bytes,
                            own_bpt=name == "pile_cipher"))
    elif der:
        failed += der
        print(f"FAILED {der}: the control (pile) is missing", flush=True)
    print("prep done" + (f"; failed: {failed}" if failed else ""), flush=True)


if __name__ == "__main__":
    main()
