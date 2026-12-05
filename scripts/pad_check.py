#!/usr/bin/env python
"""Is left-padded batched decoding with the fla cache exact? Teacher-forced comparison.

For prompts of very different lengths, run (a) one prompt at a time and (b) all prompts in one
left-padded batch, feeding the same tokens (the single run's greedy tokens) for T decode steps, and
compare the logits at the prefill position and at every decode step. In fp32 a correct
implementation differs only by kernel rounding (~1e-4); a wrong conv / recurrent state after the
varlen prefill shows up as large differences on the padded rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lightswitch import tasks  # noqa: E402
from lightswitch.model import load_model  # noqa: E402


@torch.no_grad()
def forced_logits(model, enc: list[list[int]], forced: list[list[int]], pad: int, mask_decode: bool = True):
    dev = next(model.parameters()).device
    B, L = len(enc), max(map(len, enc))
    ids = torch.full((B, L), pad, dtype=torch.long)
    mask = torch.zeros((B, L), dtype=torch.long)
    for r, e in enumerate(enc):
        ids[r, L - len(e):] = torch.tensor(e)
        mask[r, L - len(e):] = 1
    ids, mask = ids.to(dev), mask.to(dev)
    o = model.model(input_ids=ids, attention_mask=mask, use_cache=True)
    cache, out = o.past_key_values, [model.lm_head(o.last_hidden_state[:, -1]).float().cpu()]
    T = len(forced[0])
    for t in range(T):
        nxt = torch.tensor([f[t] for f in forced], device=dev)
        mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=dev)], 1)
        o = model.model(input_ids=nxt[:, None], attention_mask=mask if mask_decode else None,
                        past_key_values=cache, use_cache=True)
        cache = o.past_key_values
        out.append(model.lm_head(o.last_hidden_state[:, -1]).float().cpu())
    return torch.stack(out, 1)  # [B, T+1, V]


@torch.no_grad()
def greedy_tokens(model, e: list[int], T: int, pad: int) -> list[int]:
    toks: list[int] = []
    for _ in range(T):
        lg = forced_logits(model, [e], [toks], pad)[0, -1]
        toks.append(int(lg.argmax()))
    return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ikimyaii/GatedDeltaNet-1.3B-semi-structured-EHWS-50pct")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    mb = tasks.load_problems("mbpp", "test")
    gs = tasks.load_problems("gsm8k", "test", n_shot=0)
    prompts = [p.prompt for p in mb[:6]] + [p.prompt for p in gs[:6]]
    enc = [tok(p).input_ids for p in prompts]
    res = {"prompt_tokens": [len(e) for e in enc]}
    for dtype in (torch.float32, torch.bfloat16):
        model = load_model(a.model, "cuda", dtype)
        pad = tok.eos_token_id
        forced = [greedy_tokens(model, e, a.steps, pad) for e in enc]
        single = torch.cat([forced_logits(model, [e], [f], pad) for e, f in zip(enc, forced)], 0)
        for mask_decode in (True, False):
            batch = forced_logits(model, enc, forced, pad, mask_decode)
            d = (single - batch).abs().amax(-1)  # [B, T+1]
            agree = (single.argmax(-1) == batch.argmax(-1)).float()
            key = f"{str(dtype).split('.')[-1]}_maskdecode{int(mask_decode)}"
            res[key] = dict(max_abs_diff=[[round(float(x), 5) for x in row] for row in d],
                            argmax_agree=[[int(x) for x in row] for row in agree],
                            pad=[max(map(len, enc)) - len(e) for e in enc])
            print(key, "max |diff| per prompt (prefill, then decode steps):", flush=True)
            for r in range(len(enc)):
                print(f"  pad={res[key]['pad'][r]:4d} " + " ".join(f"{float(x):.4f}" for x in d[r]), flush=True)
        del model
        torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
