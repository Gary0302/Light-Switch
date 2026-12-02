"""Perplexity on non-overlapping windows (the Wanda / SparseGPT protocol).

`ppl` divides the summed NLL by the number of predicted tokens, windows x (seqlen - 1).
`ppl_elsa` divides the same sum by windows x seqlen, which is what ELSA's official
code (and the EHWS results document) report; it reads very slightly lower.
"""

from __future__ import annotations

import math
from contextlib import nullcontext

import torch

from .loss import lm_nll_sum


@torch.no_grad()
def perplexity(model, tokens: torch.Tensor, seqlen: int, *, batch_size: int = 4, max_windows: int | None = None,
               autocast_dtype=None) -> dict:
    device = next(model.parameters()).device
    n = tokens.numel() // seqlen
    if max_windows:
        n = min(n, max_windows)
    windows = tokens[: n * seqlen].view(n, seqlen)
    amp = (lambda: torch.autocast(device.type, dtype=autocast_dtype)) if autocast_dtype else nullcontext
    was_training = model.training
    model.eval()
    nll, count = 0.0, 0
    for b in range(0, n, batch_size):
        with amp():
            s, c = lm_nll_sum(model, windows[b : b + batch_size].to(device))
        nll += float(s)
        count += c
    model.train(was_training)
    return {"ppl": math.exp(nll / count), "ppl_elsa": math.exp(nll / (n * seqlen)), "nll": nll / count,
            "windows": n, "tokens": count}


def eval_suite(model, evals: dict[str, torch.Tensor], seqlen: int, **kw) -> dict:
    return {name: perplexity(model, toks, seqlen, **kw) for name, toks in evals.items()}
