"""Train the free slots of a sparse model (Idea 1).

Arms
  init0     W = M*W0 (free slots start at 0), only the free slots get gradients
  initorig  W = W0   (free slots start at the pruned values), only free slots train
  initnoise free slots start at Gaussian noise (see model.fill_free_noise), only free slots train
  fullft    W = W0, every position of the same linears trains (control: no switch)

Freezing is exact: the gradient of each target weight is zeroed on kept
positions by a tensor hook, and AdamW runs with weight_decay=0. A parameter
entry whose gradient is always 0 keeps m = v = 0, so its update is
0 / (sqrt(0) + eps) = 0 and the stored value never changes. Gradient clipping
only rescales, so zeros stay zeros. `verify_switch` checks this bit for bit.

Everything outside the target linears (embeddings / tied LM head, norms,
conv1d, DeltaNet gates) is frozen in all arms.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from .loss import lm_nll_sum
from .model import target_linears

ARMS = ("init0", "initorig", "initnoise", "fullft")


def setup_arm(model, masks, arm: str):
    assert arm in ARMS, arm
    lin = target_linears(model)
    for p in model.parameters():
        p.requires_grad_(False)
    params, hooks = [], []
    for name, keep_cpu in masks.items():
        w = lin[name].weight
        keep = keep_cpu.to(w.device)
        if arm == "init0":
            with torch.no_grad():
                w.mul_(keep.to(w.dtype))
        w.requires_grad_(True)
        if arm != "fullft":
            hooks.append(w.register_hook(lambda g, keep=keep: g.masked_fill(keep, 0.0)))
        params.append(w)
    n_train = sum(int((~m).sum()) if arm != "fullft" else m.numel() for m in masks.values())
    return params, hooks, n_train


def lr_at(step: int, total: int, lr: float, warmup: int, final_frac: float = 0.1) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return lr * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * t)))


def train(model, masks, arm: str, train_tokens: np.ndarray, *, seqlen: int, micro_bs: int, grad_accum: int,
          lr: float, max_steps: int | None, warmup_frac: float, clip: float, seed: int, log_path: Path,
          autocast_dtype=None, grad_ckpt: bool = False, log_every: int = 10, log=print) -> dict:
    device = next(model.parameters()).device
    params, hooks, n_train = setup_arm(model, masks, arm)
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    n_seq = len(train_tokens) // seqlen
    per_step = micro_bs * grad_accum
    steps = n_seq // per_step if max_steps is None else min(max_steps, n_seq // per_step)
    assert steps > 0, f"not enough training tokens: {n_seq} sequences, {per_step} per step"
    order = np.random.default_rng(seed).permutation(n_seq)[: steps * per_step]
    warmup = max(1, int(warmup_frac * steps))

    opt_kw = dict(lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    if device.type == "cuda":
        opt_kw["fused"] = True
    opt = torch.optim.AdamW(params, **opt_kw)
    amp = (lambda: torch.autocast(device.type, dtype=autocast_dtype)) if autocast_dtype else nullcontext
    log(f"  arm={arm} trainable={n_train:,} steps={steps} tokens/step={per_step * seqlen:,} "
        f"total_tokens={steps * per_step * seqlen:,} warmup={warmup}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    t_log, tok_log, loss_acc, n_acc = t_start, 0, 0.0, 0
    with open(log_path, "w") as fh:
        for step in range(steps):
            cur_lr = lr_at(step, steps, lr, warmup)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            step_nll, step_count = 0.0, 0
            for j in range(grad_accum):
                idx = order[step * per_step + j * micro_bs : step * per_step + (j + 1) * micro_bs]
                x = np.stack([train_tokens[i * seqlen : (i + 1) * seqlen] for i in idx]).astype(np.int64)
                x = torch.from_numpy(x).to(device, non_blocking=True)
                with amp():
                    s, c = lm_nll_sum(model, x, grad_checkpoint=True)
                (s / (c * grad_accum)).backward()
                step_nll += float(s.detach())
                step_count += c
            gnorm = torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            loss = step_nll / step_count
            loss_acc += loss
            n_acc += 1
            tok_log += per_step * seqlen
            if (step + 1) % log_every == 0 or step == 0 or step + 1 == steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                now = time.time()
                rec = dict(step=step + 1, loss=loss_acc / n_acc, lr=cur_lr, gnorm=float(gnorm),
                           tok_per_s=tok_log / (now - t_log), elapsed_s=now - t_start)
                if device.type == "cuda":
                    rec["max_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                log("  " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
                t_log, tok_log, loss_acc, n_acc = now, 0, 0.0, 0
    for h in hooks:
        h.remove()
    if grad_ckpt:
        model.gradient_checkpointing_disable()
    model.eval()
    for p in params:
        p.requires_grad_(False)
    out = dict(arm=arm, steps=steps, tokens=steps * per_step * seqlen, trainable=n_train,
               train_seconds=time.time() - t_start)
    if device.type == "cuda":
        out["max_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
    return out


@torch.no_grad()
def verify_switch(model, masks, original: dict[str, torch.Tensor]) -> dict:
    """Compare trained weights with the pre-training dense weights, per position class."""
    lin = target_linears(model)
    kept_same = kept_total = comp_changed = comp_nonzero = comp_total = 0
    for n, keep in masks.items():
        w = lin[n].weight.detach().cpu()
        w0 = original[n].to(w.dtype)
        kept_same += int((w[keep] == w0[keep]).sum())
        kept_total += int(keep.sum())
        comp = ~keep
        comp_changed += int((w[comp] != w0[comp]).sum())
        comp_nonzero += int((w[comp] != 0).sum())
        comp_total += int(comp.sum())
    return dict(
        kept_bitwise_unchanged=kept_same == kept_total,
        kept_changed_frac=1 - kept_same / kept_total,
        free_changed_vs_original_frac=comp_changed / comp_total,
        free_nonzero_frac=comp_nonzero / comp_total,
    )
