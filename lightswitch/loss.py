"""Next-token cross-entropy computed in chunks of positions.

Qwen3.5 has a 248k vocabulary, so full logits for one 2048-token sequence take
2 GB in fp32. We run the decoder once, then push the hidden states through the
LM head chunk by chunk. During training each chunk is checkpointed, so its
logits are recomputed in backward instead of being kept.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _chunk_nll(lm_head, h, y):
    logits = lm_head(h).float()
    return F.cross_entropy(logits.view(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")


def lm_nll_sum(model, input_ids: torch.Tensor, chunk: int = 1024, grad_checkpoint: bool = False):
    """Return (sum of next-token NLL over the batch, number of predicted tokens)."""
    hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
    h, y = hidden[:, :-1], input_ids[:, 1:]
    total = hidden.new_zeros((), dtype=torch.float32)
    for s in range(0, h.shape[1], chunk):
        hs, ys = h[:, s : s + chunk], y[:, s : s + chunk]
        if grad_checkpoint and torch.is_grad_enabled():
            total = total + checkpoint(_chunk_nll, model.lm_head, hs, ys, use_reentrant=False)
        else:
            total = total + _chunk_nll(model.lm_head, hs, ys)
    return total, y.numel()
