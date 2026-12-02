"""Download and tokenize the text used by the Idea 1 pipeline.

Everything is written as plain token arrays so later stages (mask, train,
eval) never touch raw text or the network:

    calib.pt         [n_calib, seqlen] int64  Wanda calibration (C4 train shard 0)
    train.npy        [n_tokens] uint32        training stream (C4 train shard 1, docs joined by EOS)
    eval_wikitext2.pt [n] int64               WikiText-2 raw test, joined with "\\n\\n"
    eval_c4.pt       [n] int64                C4 validation shard 0, docs joined by " "
    meta.json        settings + sizes

The calibration and training documents come from different C4 shards, so the
training data never overlaps the calibration set.
"""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

C4_REPO = "allenai/c4"
C4_CALIB_FILE = "en/c4-train.00000-of-01024.json.gz"
C4_TRAIN_FILES = [f"en/c4-train.{i:05d}-of-01024.json.gz" for i in range(1, 8)]
C4_VAL_FILE = "en/c4-validation.00000-of-00008.json.gz"
WIKI_REPO = "Salesforce/wikitext"
WIKI_TEST_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"


def fetch(repo: str, filename: str) -> str:
    return hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")


def download_all(n_train_shards: int = 1) -> None:
    """Fetch every raw file into the HF cache (run this where there is internet)."""
    for f in [C4_CALIB_FILE, C4_VAL_FILE, *C4_TRAIN_FILES[:n_train_shards]]:
        print("fetch", C4_REPO, f, flush=True)
        fetch(C4_REPO, f)
    print("fetch", WIKI_REPO, WIKI_TEST_FILE, flush=True)
    fetch(WIKI_REPO, WIKI_TEST_FILE)


def iter_c4_texts(path: str):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)["text"]


def build_calib(tok, n: int, seqlen: int, seed: int = 0) -> torch.Tensor:
    """Wanda/SparseGPT recipe: random C4 docs longer than seqlen, random crop."""
    docs = list(iter_c4_texts(fetch(C4_REPO, C4_CALIB_FILE)))
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        ids = tok(docs[rng.randint(0, len(docs) - 1)])["input_ids"]
        if len(ids) <= seqlen:
            continue
        start = rng.randint(0, len(ids) - seqlen - 1)
        out.append(ids[start : start + seqlen])
    return torch.tensor(out, dtype=torch.int64)


def build_train(tok, n_tokens: int, batch_docs: int = 1000) -> np.ndarray:
    """Concatenate C4 docs (EOS after each) until n_tokens are collected."""
    eos = tok.eos_token_id
    buf = np.empty(n_tokens, dtype=np.uint32)
    filled = 0
    for fname in C4_TRAIN_FILES:
        batch: list[str] = []
        for text in iter_c4_texts(fetch(C4_REPO, fname)):
            batch.append(text)
            if len(batch) < batch_docs:
                continue
            filled = _append(tok, batch, eos, buf, filled)
            batch = []
            if filled >= n_tokens:
                return buf
        if batch:
            filled = _append(tok, batch, eos, buf, filled)
        if filled >= n_tokens:
            return buf
        print(f"  shard {fname} exhausted at {filled:,} tokens", flush=True)
    raise RuntimeError(f"only {filled:,} tokens available, asked for {n_tokens:,}; add shards")


def _append(tok, texts, eos, buf, filled):
    for ids in tok(texts)["input_ids"]:
        ids = ids + [eos]
        take = min(len(ids), len(buf) - filled)
        buf[filled : filled + take] = ids[:take]
        filled += take
        if filled >= len(buf):
            break
    return filled


def build_eval_wikitext2(tok) -> torch.Tensor:
    import pyarrow.parquet as pq

    texts = pq.read_table(fetch(WIKI_REPO, WIKI_TEST_FILE)).column("text").to_pylist()
    return torch.tensor(tok("\n\n".join(texts))["input_ids"], dtype=torch.int64)


def build_eval_c4(tok, n_tokens: int, n_docs: int | None = None) -> torch.Tensor:
    """SparseGPT convention: join validation docs with spaces, keep the first n_tokens.

    n_docs=None joins as many docs as needed. n_docs=1100 is ELSA / Wanda's exact set:
    the first 1,100 docs, truncated to n_tokens (shorter if they hold fewer tokens).
    """
    docs, total = [], 0
    for text in iter_c4_texts(fetch(C4_REPO, C4_VAL_FILE)):
        docs.append(text)
        total += len(text) // 3  # cheap overestimate of tokens; trimmed below
        if (n_docs is not None and len(docs) >= n_docs) or (n_docs is None and total > 2 * n_tokens):
            break
    ids = tok(" ".join(docs))["input_ids"]
    if n_docs is None and len(ids) < n_tokens:
        raise RuntimeError(f"C4 validation gave {len(ids)} tokens < {n_tokens}")
    return torch.tensor(ids[:n_tokens], dtype=torch.int64)


def prepare(out_dir: Path, tok, *, n_calib: int, seqlen: int, train_tokens: int, c4_eval_windows: int, seed: int = 0,
            c4_eval_docs: int | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    if n_calib > 0:  # 0 when the mask comes from an already-pruned checkpoint
        print(f"calibration: {n_calib} x {seqlen}", flush=True)
        torch.save(build_calib(tok, n_calib, seqlen, seed), out_dir / "calib.pt")
    print(f"train stream: {train_tokens:,} tokens", flush=True)
    np.save(out_dir / "train.npy", build_train(tok, train_tokens))
    print("eval: wikitext2 test", flush=True)
    wt = build_eval_wikitext2(tok)
    torch.save(wt, out_dir / "eval_wikitext2.pt")
    print(f"eval: c4 validation {c4_eval_windows} x {seqlen}, docs={c4_eval_docs or 'as needed'}", flush=True)
    c4 = build_eval_c4(tok, c4_eval_windows * seqlen, c4_eval_docs)
    torch.save(c4, out_dir / "eval_c4.pt")
    meta = dict(
        n_calib=n_calib, seqlen=seqlen, train_tokens=train_tokens, c4_eval_windows=c4_eval_windows,
        c4_eval_docs=c4_eval_docs, c4_eval_tokens=int(c4.numel()),
        seed=seed, wikitext2_tokens=int(wt.numel()), tokenizer=tok.name_or_path,
        calib_file=C4_CALIB_FILE, train_file_order=C4_TRAIN_FILES, val_file=C4_VAL_FILE, wiki_file=WIKI_TEST_FILE,
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)
