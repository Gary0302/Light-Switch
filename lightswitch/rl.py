"""Private-slot SFT and GRPO for the math / code specialists (docs/rl-ehws.md).

The EHWS model's nonzeros in the pruned linears are the frozen core C. Its free slots are split in
every row into two halves, P_math and P_code (alternating in column order, so every row gives each
domain the same number of slots). A run for one domain trains only its half: a gradient hook zeroes
every other position and AdamW runs without weight decay, so C and the other half stay bit-identical
(the mechanism of Idea 1).

GRPO here is on-policy with one optimizer step per batch of rollouts (so the importance ratio is 1
and no clipping is needed), group-mean baseline without std scaling, no KL term, and a constant
normaliser (samples x max_new tokens), as in Dr. GRPO.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from . import tasks
from .generate import generate
from .model import target_linears

DOMAINS = {"math": "gsm8k", "code": "mbpp"}


def split_free_slots(keep: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    out = {d: {} for d in DOMAINS}
    for n, k in keep.items():
        free = ~k
        rank = free.to(torch.int32).cumsum(1) - 1
        first = free & (rank % 2 == 0)
        out["math"][n] = first
        out["code"][n] = free & ~first
    return out


def setup_private(model, private: dict[str, torch.Tensor]):
    """Target linears trainable, gradients kept only on `private`; every other parameter frozen."""
    lin = target_linears(model)
    for p in model.parameters():
        p.requires_grad_(False)
    params, hooks = [], []
    for n, m in private.items():
        w = lin[n].weight
        frozen = (~m).to(w.device)
        w.requires_grad_(True)
        hooks.append(w.register_hook(lambda g, frozen=frozen: g.masked_fill(frozen, 0.0)))
        params.append(w)
    return params, hooks


@torch.no_grad()
def digest(model, select: dict[str, torch.Tensor]) -> dict:
    """sha256 of the target linears' values at `select`, and how many of them are nonzero."""
    h, nz, n_all = hashlib.sha256(), 0, 0
    lin = target_linears(model)
    for n in sorted(select):
        w = lin[n].weight
        v = w[select[n].to(w.device)].float()
        h.update(n.encode())
        h.update(v.cpu().numpy().tobytes())
        nz += int((v != 0).sum())
        n_all += v.numel()
    return dict(sha=h.hexdigest()[:16], nonzero=nz, n=n_all)


@torch.no_grad()
def sync_weights(src, dst):
    s, d = target_linears(src), target_linears(dst)
    for n in s:
        d[n].weight.copy_(s[n].weight)


def lr_at(step: int, total: int, lr: float, warmup: int, final_frac: float = 0.1) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return lr * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * t)))


def token_logps(model, prompts: list[list[int]], comps: list[list[int]], pad: int):
    """log p(token | prefix) for every completion token (concatenated), and the completion lengths."""
    dev = next(model.parameters()).device
    B, L = len(prompts), max(len(p) + len(c) for p, c in zip(prompts, comps))
    ids = torch.full((B, L), pad, dtype=torch.long)
    mask = torch.zeros((B, L), dtype=torch.long)
    rows, cols, tgt = [], [], []
    for r, (p, c) in enumerate(zip(prompts, comps)):
        s = p + c
        ids[r, : len(s)] = torch.tensor(s)
        mask[r, : len(s)] = 1
        rows += [r] * len(c)
        cols += range(len(p) - 1, len(p) - 1 + len(c))
        tgt += c
    h = model.model(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False).last_hidden_state
    hs = h[torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)]
    logp = -F.cross_entropy(model.lm_head(hs).float(), torch.tensor(tgt, device=dev), reduction="none")
    return logp, [len(c) for c in comps]


def token_batches(idx: list[int], lengths: dict[int, int] | list[int], budget: int, max_n: int = 64):
    """Split idx into micro-batches of at most `budget` tokens (padded length x count) and max_n items.
    Activations take ~4 MB per token for the 1.3B model without checkpointing, so the budget bounds memory."""
    out, cur, longest = [], [], 0
    for i in idx:
        L = lengths[i]
        if cur and (max(longest, L) * (len(cur) + 1) > budget or len(cur) >= max_n):
            out.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, L)
    if cur:
        out.append(cur)
    return out


def _opt(params, lr, betas):
    kw = dict(lr=lr, betas=betas, eps=1e-8, weight_decay=0.0)
    if next(iter(params)).is_cuda:
        kw["fused"] = True
    return torch.optim.AdamW(params, **kw)


def _amp(dtype):
    return (lambda: torch.autocast("cuda", dtype=dtype)) if dtype is not None else nullcontext


def _mem():
    return round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0


def encode_pairs(tok, pairs: list[tuple[str, str]], max_len: int) -> list[tuple[list[int], list[int]]]:
    """Token ids of (prompt, target) such that prompt + target == tok(prompt + target)."""
    out, bad = [], 0
    for p, t in pairs:
        full, pi = tok(p + t).input_ids, tok(p).input_ids
        if full[: len(pi)] != pi:
            bad += 1
            continue
        if len(full) > max_len:
            continue
        out.append((pi, full[len(pi):]))
    assert bad <= 0.01 * len(pairs), f"{bad} of {len(pairs)} prompts tokenize differently inside prompt+target"
    return out


def sft(model, params, tok, pairs, *, epochs: float, lr: float, batch: int, tok_budget: int, warmup_frac: float,
        clip: float, seed: int, amp_dtype, log, log_path, max_len: int = 1024, max_steps: int | None = None) -> dict:
    """Cross-entropy on the target tokens only (prompt tokens are context)."""
    data = encode_pairs(tok, pairs, max_len)
    pad = tok.eos_token_id
    rng = random.Random(seed)
    order = []
    while len(order) < int(epochs * len(data)):
        ep = list(range(len(data)))
        rng.shuffle(ep)
        order += ep
    order = order[: int(epochs * len(data))]
    steps = len(order) // batch if max_steps is None else min(max_steps, len(order) // batch)
    warmup = max(1, int(warmup_frac * steps))
    opt, amp = _opt(params, lr, (0.9, 0.95)), _amp(amp_dtype)
    lens = [len(p) + len(t) for p, t in data]
    log(f"  sft: {len(data)} pairs (mean {sum(lens) / len(lens):.0f} tokens), epochs {epochs}, {steps} steps x {batch}, "
        f"lr {lr}, warmup {warmup}, micro-batches of <= {tok_budget} tokens")
    model.train()
    t0, hist = time.time(), []
    with open(log_path, "a") as fh:
        for step in range(steps):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, steps, lr, warmup)
            idx = order[step * batch : (step + 1) * batch]
            n_tok = sum(len(data[i][1]) for i in idx)
            tot = 0.0
            for mb in token_batches(idx, lens, tok_budget):
                with amp():
                    logp, _ = token_logps(model, [data[i][0] for i in mb], [data[i][1] for i in mb], pad)
                loss = -logp.sum() / n_tok
                loss.backward()
                tot += float(loss.detach())
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, clip))
            opt.step()
            opt.zero_grad(set_to_none=True)
            hist.append(tot)
            if (step + 1) % 10 == 0 or step == 0 or step + 1 == steps:
                rec = dict(stage="sft", step=step + 1, loss=sum(hist[-10:]) / len(hist[-10:]), gnorm=gnorm,
                           lr=opt.param_groups[0]["lr"], elapsed_s=round(time.time() - t0, 1), max_mem_gb=_mem())
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                log("  " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
    model.eval()
    return dict(steps=steps, pairs=len(data), final_loss=sum(hist[-10:]) / max(1, len(hist[-10:])),
                seconds=round(time.time() - t0, 1))


def evaluate(gen_model, tok, problems, *, max_new: int, gen_bs: int, n_examples: int = 3) -> dict:
    outs = generate(gen_model, tok, [p.prompt for p in problems], max_new, 0.0, stop=problems[0].stop,
                    batch_size=gen_bs, log=lambda *a: None)
    sc = tasks.score_many(list(zip(problems, [o["text"] for o in outs])))
    return dict(n=len(problems), acc=sum(s["reward"] for s in sc) / len(problems),
                mean_new=sum(o["n_new"] for o in outs) / len(problems),
                unstopped=sum(not o["stopped"] for o in outs) / len(problems),
                examples=[dict(pid=p.pid, reward=s["reward"], text=o["text"][:500])
                          for p, o, s in list(zip(problems, outs, sc))[:n_examples]])


def grpo(model, gen_model, params, tok, problems, *, steps: int, prompts_per_step: int, k: int, lr: float,
         temperature: float, max_new: int, tok_budget: int, clip: float, seed: int, amp_dtype, gen_bs: int, log, log_path,
         eval_fn=None, eval_every: int = 0, warmup: int = 0) -> dict:
    pad = tok.eos_token_id
    opt, amp = _opt(params, lr, (0.9, 0.99)), _amp(amp_dtype)
    dev = next(model.parameters()).device
    rng = random.Random(seed)
    order, pos = list(range(len(problems))), len(problems)
    t0, evals = time.time(), []
    log(f"  grpo: {len(problems)} problems, {steps} steps x {prompts_per_step} prompts x {k} samples, lr {lr}, "
        f"T {temperature}, max_new {max_new}")
    with open(log_path, "a") as fh:
        for step in range(steps):
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (step + 1) / warmup) if warmup else lr
            batch = []
            while len(batch) < prompts_per_step:
                if pos >= len(order):
                    rng.shuffle(order)
                    pos = 0
                batch.append(problems[order[pos]])
                pos += 1
            rep = [p for p in batch for _ in range(k)]
            tg = time.time()
            outs = generate(gen_model, tok, [p.prompt for p in rep], max_new, temperature, stop=batch[0].stop,
                            batch_size=gen_bs, seed=seed * 7919 + step, log=lambda *a: None)
            tg = time.time() - tg
            ts = time.time()
            sc = tasks.score_many(list(zip(rep, [o["text"] for o in outs])))
            ts = time.time() - ts
            r = torch.tensor([s["reward"] for s in sc]).view(len(batch), k)
            adv = (r - r.mean(1, keepdim=True)).view(-1)
            idx = [i for i in range(len(rep)) if adv[i] != 0 and outs[i]["ids"]]
            norm = len(rep) * max_new
            tt = time.time()
            gnorm = 0.0
            if idx:
                model.train()
                penc = {p.pid: tok(p.prompt).input_ids for p in batch}
                lens = {i: len(penc[rep[i].pid]) + len(outs[i]["ids"]) for i in idx}
                for mb in token_batches(idx, lens, tok_budget):
                    with amp():
                        logp, lens = token_logps(model, [penc[rep[i].pid] for i in mb], [outs[i]["ids"] for i in mb], pad)
                    a = torch.repeat_interleave(adv[mb].to(dev), torch.tensor(lens, device=dev))
                    loss = -(a * logp).sum() / norm
                    loss.backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, clip))
                opt.step()
                opt.zero_grad(set_to_none=True)
                model.eval()
                sync_weights(model, gen_model)
            tt = time.time() - tt
            c = r.sum(1)
            rec = dict(stage="grpo", step=step + 1, reward=float(r.mean()), frac_mixed=float(((c > 0) & (c < k)).float().mean()),
                       frac_solved=float((c > 0).float().mean()), n_trained=len(idx),
                       mean_new=sum(o["n_new"] for o in outs) / len(outs),
                       unstopped=sum(not o["stopped"] for o in outs) / len(outs), gnorm=gnorm,
                       gen_s=round(tg, 1), score_s=round(ts, 1), train_s=round(tt, 1),
                       elapsed_s=round(time.time() - t0, 1), max_mem_gb=_mem())
            if eval_fn is not None and eval_every and ((step + 1) % eval_every == 0 or step + 1 == steps):
                rec["eval"] = eval_fn()
                evals.append(dict(step=step + 1, **rec["eval"]))
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            log("  " + " ".join(f"{k_}={v:.4g}" if isinstance(v, float) else f"{k_}={v}"
                                for k_, v in rec.items() if k_ != "eval")
                + (f" eval={ {k_: v for k_, v in rec['eval'].items() if k_ != 'examples'} }" if "eval" in rec else ""))
    return dict(steps=steps, seconds=round(time.time() - t0, 1), evals=evals)
