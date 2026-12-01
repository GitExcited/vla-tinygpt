"""VLA with a tiny GPT: does a model that forgot a domain relearn it faster?

Arms (all start from the same random weights; stages 2 and 3 use the same data):
  A  stage 1 on TinyStories  -> stage 2 on code -> stage 3 on stories
  B  (no stage 1)            -> stage 2 on code -> stage 3 on stories
  C  stage 1 on WikiText-103 -> stage 2 on code -> stage 3 on stories
  S  (no stage 1 or 2)                          -> stage 3 on stories   (learning from scratch)

Stage 3 runs twice per arm, both copies starting from the same weights:
  seen  = the first `relearn_tokens` of A's stage-1 data (only A has read it)
  fresh = TinyStories no arm has trained on
Curves are scored on held-out TinyStories (pre_val). A "probe" also scores the seen and
fresh piles directly at a few points: if A scores better on the seen pile than on the fresh
one when stage 3 starts, specific text survived stage 2 (memorization), not just the language.

End-of-stage-2 models are saved in --ckpt-dir, so stage-3 variants (e.g. --set
relearn_steps=120) skip stages 1-2. Results are one JSON per (seed, arm) in
results/<tag>/; a finished (seed, arm) is skipped on restart.

usage:
  python vla.py --seeds 0 1 2 --mem-frac 0.33                      # real run (GPU)
  python vla.py --seeds 0 --tag onepass --set relearn_steps=120    # stage-3 variant
  python vla.py --smoke --seeds 0                                  # tiny synthetic run, CPU ok
then:  python plots.py results/main
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic cuBLAS

import argparse, copy, hashlib, json, random, time
from dataclasses import dataclass, asdict, fields, replace
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    seed: int = 0
    smoke: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    # model
    block_size: int = 256
    d_model: int = 384
    n_layer: int = 6
    n_head: int = 6
    tie_weights: bool = True       # input token table == output head (v1); v2 unties them
    # optimization (a fresh AdamW at the start of every stage, constant LR)
    batch_size: int = 32
    lr: float = 6e-4
    orth_lr: Optional[float] = None      # stage-2 LR; None = lr
    relearn_lr: Optional[float] = None   # stage-3 LR; None = lr
    weight_decay: float = 0.1
    orth_weight_decay: Optional[float] = None   # stage-2 weight decay; None = weight_decay
    # stage 2: which parts train (parts: tok, pos, block0..blockN-1, ln_f, head; comma-separated).
    # orth_trainable = only these train; orth_frozen = all but these train. Frozen parts get no
    # update and no weight decay. Empty = everything trains (as before).
    orth_trainable: str = ""
    orth_frozen: str = ""
    # stage 3: the same, for relearning (e.g. relearn_trainable=head: only the output head relearns)
    relearn_trainable: str = ""
    relearn_frozen: str = ""
    relearn_reset: str = ""        # stage 3: these parts start from fresh random weights (same draw for A and C)
    grad_clip: float = 1.0
    # stage lengths
    pretrain_steps: int = 5000
    orth_steps: int = 5000
    relearn_steps: int = 500
    # evaluation
    eval_every: int = 100          # stages 1-2
    relearn_eval_every: int = 25   # stage 3
    stage2_dense_steps: int = 0    # stage 2: also score every `stage2_dense_every` steps up to here
    stage2_dense_every: int = 10
    relearn_dense_steps: int = 0   # stage 3: also score the story test at EVERY step up to here
    stage3_eval_code: bool = False # stage 3: also score code (at the sparse points only)
    # stage 2 "depths": stage 3 is run from a snapshot taken at each of these stage-2 steps
    # ("" = only from the end of stage 2, as in v1). The last depth must equal orth_steps.
    stage2_depths: str = ""
    target_tol: float = 0.05       # "recovered" = within 5% of A's end-of-stage-1 loss
    # data sizes (tokens)
    relearn_tokens: int = 1_000_000   # ~2.4% of the ~41M stage-1 tokens
    val_tokens: int = 300_000
    data_dir: str = "data_cache"
    # stage-2 (code) data
    code_source: str = "codeparrot/codeparrot-clean-valid"   # HF dataset for stage 2 (any text works)
    orth_config: str = ""          # its HF config name, e.g. "20231101.simple" for wikimedia/wikipedia
    orth_field: str = "content"    # its text field ("text" for most non-code datasets)
    strip_comments: bool = False   # remove Python comments and docstrings from the code
    strip_strings: bool = False    # also empty every other string literal ("Hello" -> ""); needs strip_comments
    # saved for layers.py; these change nothing about training
    save_stage1: bool = False      # keep the end-of-stage-1 weights in the stages-1-2 checkpoint
    relearn_snapshots: str = ""    # stage 3, fresh pile: save weights at these steps (e.g. "1,5,10,25,50,100,500")
    relearn_snapshot_depth: int = 0   # ...for stage 3 started from this stage-2 depth (0 = last depth)

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * (self.block_size + 1)


SMOKE_OVERRIDES = dict(
    smoke=True, block_size=32, d_model=64, n_layer=2, n_head=4,
    batch_size=16, lr=3e-3, weight_decay=0.0,
    pretrain_steps=1500, orth_steps=1500, relearn_steps=300,
    eval_every=50, relearn_eval_every=10,
    relearn_tokens=16 * 33 * 20, val_tokens=20_000,
)

# v2 ("done properly", Nov 2026): untied token table, dense early scoring, stage 3 from five
# stage-2 depths, one pass over a ~4.1M-token relearning pile (500 steps x 32 x 257 tokens).
V2_OVERRIDES = dict(
    tie_weights=False,
    stage2_dense_steps=500, stage2_dense_every=10,
    relearn_dense_steps=50, stage3_eval_code=True,
    stage2_depths="100,500,1000,2000,5000",
    relearn_tokens=4_200_000,
)
# smoke version of v2, for a quick CPU check of the whole pipeline
V2_SMOKE_OVERRIDES = dict(V2_OVERRIDES, stage2_depths="100,500,1500", relearn_tokens=16 * 33 * 300,
                          stage2_dense_steps=100, relearn_dense_steps=20)

# fields that change what stages 1-2 produce; a saved checkpoint is reused only if all match
STAGE12_FIELDS = ("seed", "smoke", "block_size", "d_model", "n_layer", "n_head", "batch_size",
                  "lr", "orth_lr", "weight_decay", "grad_clip", "pretrain_steps", "orth_steps",
                  "tie_weights", "stage2_depths")
# added later; part of the key only when changed from the default, so older checkpoints stay valid
STAGE12_FIELDS_NEW = ("orth_weight_decay", "code_source", "strip_comments", "save_stage1",
                      "orth_trainable", "orth_frozen", "strip_strings", "orth_config", "orth_field")


def part_of(name: str) -> str:
    """Parameter name -> part: tok, pos, block<i>, ln_f, head."""
    if name.startswith("blocks."):
        return "block" + name.split(".")[1]
    return name.split(".")[0]


def trainable_params(model, cfg, trainable: str, frozen: str, stage: str, quiet=False):
    """Parameters that train (all of them unless `trainable` / `frozen` parts are given)."""
    if trainable and frozen:
        raise SystemExit(f"{stage}: set the trainable or the frozen parts, not both")
    names = dict(model.named_parameters())
    known = {part_of(n) for n in names}
    spec = trainable or frozen
    if not spec:
        return list(names.values())
    parts = {p.strip() for p in spec.split(",") if p.strip()}
    if parts - known:
        raise SystemExit(f"unknown parts {sorted(parts - known)}; known: {sorted(known)}")
    keep = (lambda p: p in parts) if trainable else (lambda p: p not in parts)
    if cfg.tie_weights and keep("tok") != keep("head"):
        raise SystemExit("tied weights: tok and head are one tensor, freeze both or neither")
    chosen = [v for n, v in names.items() if keep(part_of(n))]
    if not quiet:
        log(f"    {stage} trains {sorted({part_of(n) for n in names if keep(part_of(n))})}")
    return chosen


def stage2_params(model, cfg):
    return trainable_params(model, cfg, cfg.orth_trainable, cfg.orth_frozen, "stage 2")


@torch.no_grad()
def reset_parts(model, cfg):
    """Fresh random weights (the model's own init: normal(0, 0.02), zero biases, LayerNorm 1/0) for
    the parts in cfg.relearn_reset. The draw depends only on the seed, so A and C get the same one."""
    parts = {p.strip() for p in cfg.relearn_reset.split(",") if p.strip()}
    gen = torch.Generator(device="cpu").manual_seed(10_000 + cfg.seed)
    for name, p in model.named_parameters():
        if part_of(name) not in parts:
            continue
        if name.endswith("bias"):
            p.zero_()
        elif p.dim() == 1:                          # LayerNorm weight
            p.fill_(1.0)
        else:
            p.copy_(torch.randn(p.shape, generator=gen) * 0.02)


def stage3_params(model, cfg, quiet=False):
    return trainable_params(model, cfg, cfg.relearn_trainable, cfg.relearn_frozen, "stage 3", quiet)

ARMS = {"A": "pre_A", "B": None, "C": "pre_C", "S": None}   # arm -> stage-1 dataset
SUBSETS = ["seen", "fresh"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


# ---------------------------------------------------------------- data

def make_markov_language(vocab: int, rng: np.random.Generator, branching: int = 4):
    """A synthetic 'language': each token can be followed by only a few tokens."""
    nxt = rng.integers(0, vocab, size=(vocab, branching))
    probs = rng.dirichlet(np.ones(branching) * 0.5, size=vocab)   # peaky rows
    return nxt, probs


def sample_markov(lang, n_tokens: int, rng: np.random.Generator) -> np.ndarray:
    nxt, probs = lang
    cum = np.cumsum(probs, axis=1)
    u = rng.random(n_tokens)
    out = np.empty(n_tokens, dtype=np.uint16)
    t = int(rng.integers(0, nxt.shape[0]))
    for i in range(n_tokens):
        out[i] = t
        j = min(int(np.searchsorted(cum[t], u[i])), nxt.shape[1] - 1)
        t = int(nxt[t, j])
    return out


def load_smoke_data(cfg: Config):
    """Three unrelated synthetic languages standing in for TinyStories / WikiText / code."""
    vocab = 256
    rng = np.random.default_rng(1234)
    L_pre, L_other, L_orth = (make_markov_language(vocab, rng) for _ in range(3))
    n_pre = cfg.pretrain_steps * cfg.tokens_per_step
    n_orth = cfg.orth_steps * cfg.tokens_per_step
    pre_all = sample_markov(L_pre, n_pre + cfg.relearn_tokens, rng)
    data = {
        "pre_A": pre_all[:n_pre],
        "pre_C": sample_markov(L_other, n_pre, rng),
        "orth": sample_markov(L_orth, n_orth, rng),
        "orth_val": sample_markov(L_orth, cfg.val_tokens, rng),
        "pre_val": sample_markov(L_pre, cfg.val_tokens, rng),
        "relearn_seen": pre_all[:cfg.relearn_tokens],
        "relearn_fresh": pre_all[n_pre:n_pre + cfg.relearn_tokens],
    }
    return data, vocab


def strip_python(src: str, strings: bool = False):
    """Python source with comments and docstrings removed, or None if it can't be tokenized.

    Removed: every # comment, and every statement that is only a string literal (docstrings,
    and the rare bare string). Kept: all other strings, identifiers, code. Runs of blank lines
    left behind are collapsed to one blank line, and trailing spaces are dropped.
    strings=True also empties every other string literal, keeping its prefix and quotes
    ('Hello world' -> '', f"x = {x}!" -> f"{x}"), so no English is left in strings either.
    """
    import io, re, tokenize
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError, ValueError):
        return None
    lines = src.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))

    def off(rc):
        r, c = rc
        return starts[r - 1] + c if r - 1 < len(starts) else len(src)

    FSTRING_MIDDLE = getattr(tokenize, "FSTRING_MIDDLE", -1)   # Python 3.12+ splits f-strings up
    skip = (tokenize.NL, tokenize.COMMENT)
    cuts = []
    prev_sig = tokenize.NEWLINE                    # the file starts a new statement
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.type == tokenize.COMMENT:
            cuts.append((off(t.start), off(t.end)))
        elif strings and t.type == FSTRING_MIDDLE:      # literal text inside an f-string (3.12+)
            cuts.append((off(t.start), off(t.end)))
        elif t.type == tokenize.STRING and prev_sig in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
            j = i                                  # implicit concatenation: "a" "b"
            while j + 1 < len(toks) and toks[j + 1].type in (tokenize.STRING,) + skip:
                j += 1
            k = j + 1
            while k < len(toks) and toks[k].type in skip:
                k += 1
            if k >= len(toks) or toks[k].type in (tokenize.NEWLINE, tokenize.ENDMARKER):
                cuts.append((off(t.start), off(toks[j].end)))
                prev_sig = tokenize.STRING
                i = j + 1
                continue
        if strings and t.type == tokenize.STRING:       # not a docstring: keep prefix + quotes only
            m = re.match(r"([A-Za-z]*)('''|\"\"\"|'|\")", t.string)
            a, b = off(t.start), off(t.end)
            if m and t.string.endswith(m.group(2)) and b - a == len(t.string):
                body_a, body_b = a + len(m.group(0)), b - len(m.group(2))
                if body_b > body_a:
                    cuts.append((body_a, body_b))
        if t.type not in skip:
            prev_sig = t.type
        i += 1

    def whole_lines(a, b):
        """Widen a cut to the full line(s) when nothing but whitespace shares them."""
        ls = src.rfind("\n", 0, a) + 1
        le = src.find("\n", b)
        le = len(src) if le == -1 else le + 1
        if not src[ls:a].strip() and not src[b:le].strip():
            return ls, le
        return a, b

    out, pos = [], 0
    for a, b in sorted(whole_lines(a, b) for a, b in cuts):
        if a >= pos:
            out.append(src[pos:a])
            pos = b
    out.append(src[pos:])
    text = "".join(out)
    text = re.sub(r"[ \t]+(?=\n)", "", text)           # trailing spaces
    text = re.sub(r"\n{3,}", "\n\n", text)             # at most one blank line in a row
    return text if text.strip() else None


def _stream_tokens(enc, n_tokens, path, field, name=None, split="train", transform=None, stats=None):
    """Tokenize documents from a streamed HF dataset until n_tokens are collected.

    `transform(text)` may rewrite a document or return None to drop it; `stats` (a dict)
    collects characters before/after and the number of dropped documents."""
    from datasets import load_dataset
    ds = load_dataset(path, name, split=split, streaming=True)
    pieces, total = [], 0
    for ex in ds:
        text = ex[field]
        if not text or not text.strip():
            continue
        if transform is not None:
            new = transform(text)
            if stats is not None:
                stats["docs"] = stats.get("docs", 0) + 1
                stats["chars_before"] = stats.get("chars_before", 0) + len(text)
                stats["chars_after"] = stats.get("chars_after", 0) + (len(new) if new else 0)
                stats["dropped"] = stats.get("dropped", 0) + (new is None)
            if new is None:
                continue
            text = new
        ids = enc.encode_ordinary(text)
        ids.append(enc.eot_token)                 # document separator
        pieces.append(np.asarray(ids, dtype=np.uint16))
        total += len(ids)
        if total >= n_tokens:
            break
    if total < n_tokens:
        raise RuntimeError(f"{path}: only {total} tokens available, wanted {n_tokens}")
    return np.concatenate(pieces)[:n_tokens]


def load_real_data(cfg: Config):
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")           # vocab 50257 < 65536, so uint16 is enough
    n_pre = cfg.pretrain_steps * cfg.tokens_per_step
    n_orth = cfg.orth_steps * cfg.tokens_per_step
    os.makedirs(cfg.data_dir, exist_ok=True)
    suffix = ""
    if cfg.code_source != Config.code_source:
        suffix += "_" + cfg.code_source.replace("/", "-")
    if cfg.orth_config:
        suffix += "_" + cfg.orth_config.replace("/", "-")
    if cfg.strip_strings and not cfg.strip_comments:
        raise SystemExit("strip_strings needs strip_comments=1")
    if cfg.strip_comments:
        suffix += "_nocomments"
    if cfg.strip_strings:
        suffix += "_nostrings"
    cache = os.path.join(cfg.data_dir, f"real_{n_pre}_{n_orth}_{cfg.relearn_tokens}_{cfg.val_tokens}{suffix}.npz")
    if os.path.exists(cache):
        return dict(np.load(cache)), enc.n_vocab

    log(f"downloading + tokenizing data (first run only) -> {cache}")
    pre_all = _stream_tokens(enc, n_pre + cfg.relearn_tokens, "roneneldan/TinyStories", "text")
    pre_val = _stream_tokens(enc, cfg.val_tokens, "roneneldan/TinyStories", "text", split="validation")
    pre_C = _stream_tokens(enc, n_pre, "Salesforce/wikitext", "text", name="wikitext-103-raw-v1")
    stats = {}
    orth_all = _stream_tokens(enc, n_orth + cfg.val_tokens, cfg.code_source, cfg.orth_field,
                              name=cfg.orth_config or None,
                              transform=((lambda s: strip_python(s, strings=cfg.strip_strings))
                                         if cfg.strip_comments else None), stats=stats)
    if stats:
        stats["kept_char_fraction"] = stats["chars_after"] / max(stats["chars_before"], 1)
        log(f"code stripping: {stats}")
        with open(cache.replace(".npz", "_strip_stats.json"), "w") as f:
            json.dump(stats, f, indent=1)
    data = {
        "pre_A": pre_all[:n_pre],
        "pre_C": pre_C,
        "orth": orth_all[:n_orth],
        "orth_val": orth_all[n_orth:],
        "pre_val": pre_val,
        "relearn_seen": pre_all[:cfg.relearn_tokens],
        "relearn_fresh": pre_all[n_pre:],
    }
    np.savez(cache, **data)
    return data, enc.n_vocab


def to_chunks(tokens, block_size):
    row_len = block_size + 1
    num_rows = len(tokens) // row_len
    if num_rows == 0:
        raise ValueError(f"need at least {row_len} tokens, got {len(tokens)}")
    return torch.from_numpy(tokens[:num_rows * row_len].astype(np.int64)).view(num_rows, row_len)


class BatchStream:
    def __init__(self, chunks, batch_size, seed, device):
        if chunks.shape[0] < batch_size:
            raise ValueError(f"{chunks.shape[0]} rows can't fill a batch of {batch_size}")
        self.chunks, self.batch_size, self.device = chunks, batch_size, device
        self.gen = torch.Generator().manual_seed(seed)   # private RNG, never the global one
        self._new_epoch()

    def _new_epoch(self):
        self.order = torch.randperm(self.chunks.shape[0], generator=self.gen)
        self.pos = 0

    def next(self):
        if self.pos + self.batch_size > len(self.order):
            self._new_epoch()
        idx = self.order[self.pos:self.pos + self.batch_size]
        self.pos += self.batch_size
        batch = self.chunks[idx]
        return batch[:, :-1].to(self.device), batch[:, 1:].to(self.device)


# ---------------------------------------------------------------- model

class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.d_model
        self.n_head = cfg.n_head
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(a)
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, cfg: Config, vocab: int):
        super().__init__()
        self.tok = nn.Embedding(vocab, cfg.d_model)
        self.pos = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, vocab, bias=False)
        if cfg.tie_weights:
            self.head.weight = self.tok.weight    # weight tying (v1)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


# ---------------------------------------------------------------- training

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@torch.no_grad()
def eval_loss(model, chunks, cfg: Config) -> float:
    """Mean next-token loss over ALL rows of a fixed held-out set, in fixed order."""
    model.eval()
    total, n = 0.0, 0
    for i in range(0, chunks.shape[0], cfg.batch_size):
        batch = chunks[i:i + cfg.batch_size].to(cfg.device)
        loss = model(batch[:, :-1], batch[:, 1:])[1]
        total += loss.item() * batch.shape[0]
        n += batch.shape[0]
    model.train()
    return total / n


def train_stage(model, stream, steps, lr, cfg, eval_sets, eval_every, stage, step_offset=0,
                dense_until=0, dense_every=1, dense_sets=None, snapshot_at=(), snapshots=None,
                weight_decay=None, params=None):
    """Train for `steps` steps; return a log of evals (including step 0, before any update).

    Sparse points (every `eval_every` steps, and the last step) score all `eval_sets`.
    Dense points (every `dense_every` steps up to `dense_until`) score only `dense_sets`
    (default: all). At each step in `snapshot_at` a CPU copy of the weights goes into
    `snapshots[step]`. Neither evals nor snapshots change the training itself.
    `weight_decay` overrides cfg.weight_decay for this stage; `params` (default: all) are the
    parameters the optimizer updates -- the rest stay exactly as they are.
    """
    wd = cfg.weight_decay if weight_decay is None else weight_decay
    params = list(model.parameters()) if params is None else params
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    model.train()
    rows = []
    dense_sets = list(eval_sets) if dense_sets is None else dense_sets

    def record(step, train_loss, names):
        row = {"stage": stage, "step": step, "global_step": step_offset + step, "train_loss": train_loss}
        row.update({name: eval_loss(model, eval_sets[name], cfg) for name in names})
        rows.append(row)

    record(0, None, list(eval_sets))
    for s in range(1, steps + 1):
        x, y = stream.next()
        loss = model(x, y)[1]        # [1] only: holding the logits through backward wastes ~1.5 GB
        model.zero_grad(set_to_none=True)   # all parameters, so frozen ones never pile up gradients
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        if s % 1000 == 0:
            log(f"    {stage} step {s}/{steps}")
        if s in snapshot_at:
            snapshots[s] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if s % eval_every == 0 or s == steps:
            record(s, loss.item(), list(eval_sets))
        elif s <= dense_until and s % dense_every == 0:
            record(s, loss.item(), dense_sets)
    return rows


def probe(model, chunks, cfg: Config) -> dict:
    """Loss on the held-out story test and directly on the two stage-3 piles."""
    return {name: eval_loss(model, chunks[key], cfg)
            for name, key in (("pre_val", "pre_val"), ("seen_pile", "relearn_seen"),
                              ("fresh_pile", "relearn_fresh"))}


def stage2_depths(cfg: Config) -> list:
    """Stage-2 steps that stage 3 is run from; always ends with orth_steps."""
    if not cfg.stage2_depths:
        return [cfg.orth_steps]
    depths = sorted(int(d) for d in cfg.stage2_depths.split(","))
    if depths[-1] != cfg.orth_steps or depths[0] < 1:
        raise SystemExit(f"stage2_depths {cfg.stage2_depths}: must be >= 1 and end at orth_steps={cfg.orth_steps}")
    return depths


def stage12_key(cfg: Config) -> str:
    d = {f: getattr(cfg, f) for f in STAGE12_FIELDS}
    d.update({f: getattr(cfg, f) for f in STAGE12_FIELDS_NEW if getattr(cfg, f) != getattr(Config, f)})
    blob = json.dumps(d, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:8]


def relearn_snapshot_steps(cfg: Config) -> set:
    return {int(s) for s in cfg.relearn_snapshots.split(",")} if cfg.relearn_snapshots else set()


def run_seed(cfg: Config, chunks: dict, vocab: int, arms, out_dir: str, ckpt_dir: str, tag: str = "run"):
    set_seed(cfg.seed)
    init_state = copy.deepcopy(TinyGPT(cfg, vocab).state_dict())   # same init for every arm
    eval_sets = {"pre_val": chunks["pre_val"], "orth_val": chunks["orth_val"]}
    orth_lr = cfg.orth_lr or cfg.lr
    relearn_lr = cfg.relearn_lr or cfg.lr

    def model_from(state):
        m = TinyGPT(cfg, vocab).to(cfg.device)
        m.load_state_dict(state)
        return m

    depths = stage2_depths(cfg)
    final = depths[-1]
    s3_sets = {"pre_val": chunks["pre_val"]}
    if cfg.stage3_eval_code:
        s3_sets["orth_val"] = chunks["orth_val"]

    for arm in arms:
        stage1 = ARMS[arm]
        out = os.path.join(out_dir, f"seed{cfg.seed}_arm{arm}.json")
        if os.path.exists(out):
            log(f"seed {cfg.seed} arm {arm}: already done ({out})")
            continue
        t0 = time.time()
        ckpt = os.path.join(ckpt_dir, f"seed{cfg.seed}_arm{arm}_{stage12_key(cfg)}.pt")

        if arm == "S":                                   # no stages 1-2: relearn from the init
            by_depth, stages12, probes = {final: init_state}, [], {}
        elif os.path.exists(ckpt):
            saved = torch.load(ckpt, map_location="cpu")
            by_depth, stages12, probes = saved["depths"], saved["stages12"], saved["probes"]
            log(f"seed {cfg.seed} arm {arm}: stages 1-2 loaded from {ckpt}")
        else:
            model = model_from(init_state)
            stages12, probes, g = [], {}, 0
            stage1_state = None
            if stage1 is not None:
                # same stream seed for A and C: same shuffle order, different data
                s1 = BatchStream(chunks[stage1], cfg.batch_size, cfg.seed + 1, cfg.device)
                stages12 += train_stage(model, s1, cfg.pretrain_steps, cfg.lr, cfg, eval_sets,
                                        cfg.eval_every, "1_pretrain", g)
                g += cfg.pretrain_steps
                probes["after_stage1"] = probe(model, chunks, cfg)
                if cfg.save_stage1:
                    stage1_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            s2 = BatchStream(chunks["orth"], cfg.batch_size, cfg.seed + 2, cfg.device)
            by_depth = {}
            stages12 += train_stage(model, s2, cfg.orth_steps, orth_lr, cfg, eval_sets,
                                    cfg.eval_every, "2_orth", g,
                                    dense_until=cfg.stage2_dense_steps,
                                    dense_every=cfg.stage2_dense_every,
                                    snapshot_at=set(depths), snapshots=by_depth,
                                    weight_decay=cfg.orth_weight_decay,
                                    params=stage2_params(model, cfg))
            os.makedirs(ckpt_dir, exist_ok=True)
            saved = {"depths": by_depth, "stages12": stages12, "probes": probes, "config": asdict(cfg)}
            if stage1_state is not None:
                saved["stage1"] = stage1_state
            torch.save(saved, ckpt)
            del model, saved

        # stage 3 from every stage-2 depth: the fresh pile always, the seen pile at the end
        # of stage 2 only (the v1 memorization probe).
        relearn_by_depth = {}
        snap_steps = relearn_snapshot_steps(cfg)
        snap_depth = cfg.relearn_snapshot_depth or final
        if snap_steps and arm != "S" and snap_depth not in depths:
            raise SystemExit(f"relearn_snapshot_depth {snap_depth} is not one of the stage-2 depths {depths}")
        for depth in depths if arm != "S" else [final]:
            offset = 0 if arm == "S" else (cfg.pretrain_steps if stage1 else 0) + depth
            subsets = SUBSETS if depth == final else ["fresh"]
            relearn_by_depth[str(depth)] = {}
            for sub in subsets:
                m = model_from(by_depth[depth])          # every pile branches from the same weights
                if cfg.relearn_reset:
                    reset_parts(m, cfg)
                if sub == subsets[0]:
                    probes[f"stage3_start_d{depth}"] = probe(m, chunks, cfg)
                    if depth == final:
                        probes["stage3_start"] = probes[f"stage3_start_d{depth}"]
                s3 = BatchStream(chunks[f"relearn_{sub}"], cfg.batch_size, cfg.seed + 3, cfg.device)
                take = snap_steps if (snap_steps and sub == "fresh" and arm != "S" and depth == snap_depth) else set()
                snaps = {}
                relearn_by_depth[str(depth)][sub] = train_stage(
                    m, s3, cfg.relearn_steps, relearn_lr, cfg, s3_sets, cfg.relearn_eval_every,
                    f"3_relearn_{sub}", offset, dense_until=cfg.relearn_dense_steps,
                    dense_every=1, dense_sets=["pre_val"], snapshot_at=take, snapshots=snaps,
                    params=stage3_params(m, cfg, quiet=bool(relearn_by_depth) and len(relearn_by_depth) > 1))
                if take:
                    snap_path = os.path.join(ckpt_dir, f"{tag}_seed{cfg.seed}_arm{arm}_relearn_d{depth}.pt")
                    torch.save({"steps": snaps, "depth": depth, "config": asdict(cfg),
                                "stage12_ckpt": os.path.basename(ckpt)}, snap_path)
                    del snaps
                if depth == final:
                    probes[f"stage3_end_{sub}"] = probe(m, chunks, cfg)
                del m
        relearn = relearn_by_depth[str(final)]           # v1 layout, read by plots.py

        with open(out, "w") as f:
            json.dump({"arm": arm, "seed": cfg.seed, "config": asdict(cfg),
                       "stages12": stages12, "probes": probes, "relearn": relearn,
                       "relearn_by_depth": relearn_by_depth}, f, indent=1)
        if cfg.device == "cuda":
            torch.cuda.empty_cache()
        start = probes["stage3_start"]
        log(f"seed {cfg.seed} arm {arm} done in {time.time() - t0:.0f}s | stage-3 start: "
            f"story test {start['pre_val']:.3f}, seen pile {start['seen_pile']:.3f}, "
            f"fresh pile {start['fresh_pile']:.3f} | end (fresh): {relearn['fresh'][-1]['pre_val']:.3f}")


def parse_set(items):
    """--set key=value overrides, typed by the Config field."""
    types = {f.name: f.type for f in fields(Config)}
    out = {}
    for item in items:
        k, v = item.split("=", 1)
        if k not in types:
            raise SystemExit(f"unknown config field: {k}")
        t = types[k]
        if v.lower() == "none":
            out[k] = None
        elif t is bool:
            out[k] = v.lower() in ("1", "true", "yes")
        elif t is int:
            out[k] = int(v)
        elif "float" in str(t):          # float or Optional[float]
            out[k] = float(v)
        else:
            out[k] = v
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--tag", default=None,
                   help="results go to <results-dir>/<tag>/ (default: main for v1, v2 for v2)")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--smoke", action="store_true", help="tiny synthetic data and model")
    p.add_argument("--preset", choices=["v1", "v2"], default="v1",
                   help="v2 = untied tokens, dense scoring, stage 3 from five stage-2 depths")
    p.add_argument("--prepare-only", action="store_true",
                   help="download/tokenize the data into the cache, then exit")
    p.add_argument("--mem-frac", type=float, default=None,
                   help="cap this process's share of GPU memory (0.33 = 32 GB on the lab server)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override Config fields")
    args = p.parse_args()

    cfg = Config()
    if args.smoke:
        cfg = replace(cfg, **SMOKE_OVERRIDES)
    if args.preset == "v2":
        cfg = replace(cfg, **(V2_SMOKE_OVERRIDES if args.smoke else V2_OVERRIDES))
    cfg = replace(cfg, **parse_set(args.set))
    stage2_depths(cfg)                                   # fail early on bad depths
    if cfg.device == "cuda" and args.mem_frac:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)

    log(f"device {cfg.device}" + (f" ({torch.cuda.get_device_name(0)})" if cfg.device == "cuda" else ""))
    data, vocab = load_smoke_data(cfg) if cfg.smoke else load_real_data(cfg)
    if args.prepare_only:
        log("data ready; --prepare-only, exiting")
        return
    chunks = {k: to_chunks(v, cfg.block_size) for k, v in data.items()}
    tag = args.tag or ("v2" if args.preset == "v2" else "main")
    out_dir = os.path.join(args.results_dir, tag)
    os.makedirs(out_dir, exist_ok=True)
    for seed in args.seeds:
        log(f"=== seed {seed} ===")
        run_seed(replace(cfg, seed=seed), chunks, vocab, args.arms, out_dir, args.ckpt_dir, tag)
    log(f"all done -> {out_dir}   (plot with: python plots.py {out_dir})")


if __name__ == "__main__":
    main()
