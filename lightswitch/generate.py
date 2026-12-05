"""Batched sampling for fla (and HF) causal LMs: left padding, recurrent cache, stop strings.

fla layers unpad by attention_mask (varlen kernels), so a left-padded batch gives each prompt its own
recurrent state. Logits are computed for the last position only (the full prefill logits of a
64 x 1,400-token batch would be ~11 GB in fp32).
"""

from __future__ import annotations

import time

import torch


def _sample(logits: torch.Tensor, temperature: float, top_p: float, gen: torch.Generator | None) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits.float() / temperature, -1)
    if top_p < 1.0:
        sp, si = probs.sort(-1, descending=True)
        drop = sp.cumsum(-1) - sp > top_p
        sp = sp.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter_(-1, si, sp)
    return torch.multinomial(probs, 1, generator=gen).squeeze(-1)


def _stop_prefix(tok, seq: list[int], stop) -> tuple[int, bool]:
    """Shortest prefix of `seq` whose decoding contains a stop string (binary search; containment is
    monotone in the prefix length). Returns (length, found)."""
    if not stop:
        return len(seq), False
    has = lambda j: any(s in tok.decode(seq[:j], skip_special_tokens=True) for s in stop)  # noqa: E731
    if not has(len(seq)):
        return len(seq), False
    lo, hi = 1, len(seq)
    while lo < hi:
        mid = (lo + hi) // 2
        if has(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo, True


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new: int, temperature: float = 0.0, top_p: float = 1.0,
             stop=(), batch_size: int = 32, seed: int = 0, check_every: int = 8, mask_decode: bool = True,
             log=print) -> list[dict]:
    """Returns, in input order, dict(text, ids, n_new, stopped) per prompt.

    `ids` are the sampled tokens up to and including the token that completes the first stop string
    (or the EOS token), i.e. exactly what a policy-gradient step should score. `text` is their decoding,
    cut before the stop string. `n_new` counts generated tokens until the sequence was marked finished
    (stop strings are checked every `check_every` steps). With mask_decode=False the decode steps run
    without attention_mask (every new token is real; the prompt padding is already folded into the
    per-sequence state by the varlen prefill)."""
    dev = next(model.parameters()).device
    eos, pad = tok.eos_token_id, (tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    enc = [tok(p).input_ids for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: -len(enc[i]))
    out: list[dict | None] = [None] * len(prompts)
    t0, n_tok = time.time(), 0
    for b0 in range(0, len(order), batch_size):
        idx = order[b0 : b0 + batch_size]
        B, L = len(idx), max(len(enc[i]) for i in idx)
        ids = torch.full((B, L), pad, dtype=torch.long)
        mask = torch.zeros((B, L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, L - len(enc[i]):] = torch.tensor(enc[i])
            mask[r, L - len(enc[i]):] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        gen = torch.Generator(device=dev).manual_seed(seed * 1_000_003 + b0) if temperature > 0 else None
        o = model.model(input_ids=ids, attention_mask=mask, use_cache=True)
        cache, logits = o.past_key_values, model.lm_head(o.last_hidden_state[:, -1])
        new = torch.empty((B, 0), dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        n_new = torch.zeros(B, dtype=torch.long, device=dev)
        stopped = [False] * B
        for t in range(max_new):
            nxt = _sample(logits, temperature, top_p, gen)
            nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
            new = torch.cat([new, nxt[:, None]], 1)
            n_new += (~done).long()
            done |= nxt == eos
            if stop and ((t + 1) % check_every == 0 or t + 1 == max_new):
                for r in range(B):
                    if not stopped[r] and not bool(done[r]):
                        txt = tok.decode(new[r].tolist(), skip_special_tokens=True)
                        if any(s in txt for s in stop):
                            stopped[r] = True
                            done[r] = True
            if bool(done.all()) or t + 1 == max_new:
                break
            mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=dev)], 1)
            o = model.model(input_ids=nxt[:, None], attention_mask=mask if mask_decode else None,
                            past_key_values=cache, use_cache=True)
            cache, logits = o.past_key_values, model.lm_head(o.last_hidden_state[:, -1])
        new = new.tolist()
        for r, i in enumerate(idx):
            seq = new[r][: int(n_new[r])]
            keep, hit = _stop_prefix(tok, seq, stop)
            if hit:
                seq = seq[:keep]
            elif eos in seq:
                seq = seq[: seq.index(eos) + 1]
                hit = True
            txt = tok.decode([t for t in seq if t != eos], skip_special_tokens=True)
            cut = min([txt.find(s) for s in stop if s in txt], default=-1)
            out[i] = dict(text=txt if cut < 0 else txt[:cut], ids=seq, n_new=int(n_new[r]), stopped=bool(hit))
            n_tok += int(n_new[r])
        del cache, o
        if (b0 // batch_size) % 10 == 0:
            el = time.time() - t0
            log(f"  gen {min(b0 + batch_size, len(order))}/{len(order)} prompts, {n_tok:,} tokens, "
                f"{n_tok / max(el, 1e-9):,.0f} tok/s, {el:.0f}s")
    return out
