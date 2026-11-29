"""Wanda pruning (Sun et al., 2023) with an N:M pattern, layer by layer.

score_ij = |W_ij| * ||X_j||_2, where X_j is input feature j over all
calibration tokens. In every group of M consecutive input columns of a row we
keep the N highest scores. Like the reference implementation, block i is
calibrated on inputs that already went through the pruned blocks 0..i-1.

To stay independent of the architecture (Qwen3.5 mixes Gated DeltaNet and full
attention blocks, each with its own mask kwargs), block i's statistics come
from a normal model forward that is stopped right after block i, instead of
replaying cached block inputs. That costs about n_layers/2 full forwards over
the calibration set, which is seconds to minutes on a GPU.
"""

from __future__ import annotations

import time
from contextlib import nullcontext

import torch

from .model import layer_index, target_linears


class _StopForward(Exception):
    pass


def nm_mask(score: torch.Tensor, n: int = 2, m: int = 4) -> torch.Tensor:
    rows, cols = score.shape
    assert cols % m == 0, f"input dim {cols} not divisible by {m}"
    groups = score.view(rows, cols // m, m)
    keep = torch.zeros_like(groups, dtype=torch.bool)
    keep.scatter_(-1, groups.topk(n, dim=-1).indices, True)
    return keep.view(rows, cols)


@torch.no_grad()
def wanda_nm(model, calib: torch.Tensor, *, n: int = 2, m: int = 4, batch_size: int = 8, autocast_dtype=None, log=print):
    """Prune `model` in place to N:M and return {linear name: keep mask (bool, cpu)}."""
    device = next(model.parameters()).device
    lin = target_linears(model)
    blocks = model.model.layers
    masks = {}
    amp = (lambda: torch.autocast(device.type, dtype=autocast_dtype)) if autocast_dtype else nullcontext
    for i, block in enumerate(blocks):
        t0 = time.time()
        names = [k for k in lin if layer_index(k) == i]
        sq = {k: torch.zeros(lin[k].in_features, dtype=torch.float64, device=device) for k in names}
        hooks = []
        for k in names:
            def acc(mod, args, out, k=k):
                x = args[0].reshape(-1, args[0].shape[-1]).to(torch.float32)
                sq[k] += (x * x).sum(0, dtype=torch.float64)
            hooks.append(lin[k].register_forward_hook(acc))

        def stop(mod, args, out):
            raise _StopForward
        hooks.append(block.register_forward_hook(stop))
        try:
            for b in range(0, calib.shape[0], batch_size):
                try:
                    with amp():
                        model(input_ids=calib[b : b + batch_size].to(device), use_cache=False)
                except _StopForward:
                    pass
        finally:
            for h in hooks:
                h.remove()

        for k in names:
            w = lin[k].weight
            score = w.abs().to(torch.float32) * sq[k].sqrt().to(torch.float32)[None, :]
            keep = nm_mask(score, n, m)
            w.mul_(keep.to(w.dtype))
            masks[k] = keep.cpu()
        log(f"  wanda block {i:2d}: {len(names)} linears, {time.time() - t0:.1f}s")
    return masks
