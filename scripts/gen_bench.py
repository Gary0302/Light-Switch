#!/usr/bin/env python
"""Generation speed for RL rollouts: decode with / without attention_mask, batch 64 / 128 / 256,
8-shot and zero-shot GSM8K prompts. Checks that every setting gives the reference greedy tokens."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lightswitch import tasks  # noqa: E402
from lightswitch.generate import generate  # noqa: E402
from lightswitch.model import load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ikimyaii/GatedDeltaNet-1.3B-semi-structured-EHWS-50pct")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    model = load_model(a.model, "cuda", torch.bfloat16)
    res = []
    for shots in (8, 0):
        prompts = [p.prompt for p in tasks.load_problems("gsm8k", "test", n_shot=shots)[: a.n]]
        ref = None
        for mask_decode, bs in [(True, 64), (False, 64), (False, 128), (False, 256), (True, 256)]:
            torch.cuda.synchronize()
            t0 = time.time()
            outs = generate(model, tok, prompts, a.max_new, 0.0, batch_size=bs, mask_decode=mask_decode,
                            log=lambda *x: None)
            torch.cuda.synchronize()
            dt = time.time() - t0
            ids = [o["ids"] for o in outs]
            ref = ref or ids
            same = sum(x == y for x, y in zip(ids, ref)) / len(ids)
            r = dict(shots=shots, mask_decode=mask_decode, bs=bs, seconds=round(dt, 1),
                     tok_s=round(sum(o["n_new"] for o in outs) / dt), same_as_ref=same,
                     max_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            print(json.dumps(r), flush=True)
            res.append(r)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
