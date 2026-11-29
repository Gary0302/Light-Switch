"""Model loading, the set of prunable linears, and keep-mask helpers.

A keep-mask is a bool tensor per linear: True where the sparse model keeps the
weight (M), False on the free slots (the complement, 1 - M).
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

# Gated DeltaNet gate projections (16 x hidden): tiny, and they set the decay and
# write strength of the linear-attention state, so we keep them dense.
DEFAULT_SKIP = ("linear_attn.in_proj_a", "linear_attn.in_proj_b")


def load_model(model_id: str, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32):
    """Load the text-only causal LM (Qwen3.5 checkpoints are vision-language)."""
    cfg = AutoConfig.from_pretrained(model_id)
    if cfg.model_type == "qwen3_5":
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

        model = Qwen3_5ForCausalLM.from_pretrained(model_id, config=cfg.text_config, dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    model.config.use_cache = False
    return model.to(device).eval()


def target_linears(model: nn.Module, skip=DEFAULT_SKIP) -> "OrderedDict[str, nn.Linear]":
    """Every nn.Linear inside the decoder blocks, minus the skipped names."""
    out = OrderedDict()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and ".layers." in name and not any(name.endswith(s) for s in skip):
            out[name] = mod
    return out


def layer_index(name: str) -> int:
    parts = name.split(".")
    return int(parts[parts.index("layers") + 1])


# ---------------------------------------------------------------- mask io

def save_masks(masks: dict[str, torch.Tensor], path, meta: dict | None = None) -> str:
    packed = {n: torch.from_numpy(np.packbits(m.cpu().numpy().reshape(-1))) for n, m in masks.items()}
    shapes = {n: tuple(m.shape) for n, m in masks.items()}
    digest = masks_digest(masks)
    torch.save({"packed": packed, "shapes": shapes, "meta": meta or {}, "sha256": digest}, path)
    return digest


def load_masks(path) -> tuple[dict[str, torch.Tensor], dict]:
    blob = torch.load(path, weights_only=False)
    masks = {}
    for n, p in blob["packed"].items():
        shape = blob["shapes"][n]
        flat = np.unpackbits(p.numpy())[: int(np.prod(shape))]
        masks[n] = torch.from_numpy(flat.astype(bool)).view(shape)
    assert masks_digest(masks) == blob["sha256"], "mask file corrupted"
    return masks, {"meta": blob["meta"], "sha256": blob["sha256"]}


def masks_digest(masks: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for n in sorted(masks):
        h.update(n.encode())
        h.update(np.packbits(masks[n].cpu().numpy().reshape(-1)).tobytes())
    return h.hexdigest()


def check_2of4(mask: torch.Tensor) -> bool:
    """Exactly 2 kept in every group of 4 consecutive input columns."""
    groups = mask.view(mask.shape[0], -1, 4).sum(-1)
    return bool((groups == 2).all())


@torch.no_grad()
def apply_keep(model: nn.Module, masks: dict[str, torch.Tensor]) -> None:
    """Zero the free slots in place (switch OFF)."""
    lin = target_linears(model)
    for n, m in masks.items():
        w = lin[n].weight
        w.mul_(m.to(w.device, w.dtype))


@torch.no_grad()
def snapshot(model: nn.Module, names) -> dict[str, torch.Tensor]:
    """Exact CPU copy of the given linears' weights.

    Stored as bf16 when that is lossless (true for bf16 checkpoints loaded in
    fp32), otherwise in the weight's own dtype.
    """
    lin = target_linears(model)
    out = {}
    for n in names:
        w = lin[n].weight.detach().to("cpu")
        b = w.to(torch.bfloat16)
        out[n] = b if torch.equal(b.to(w.dtype), w) else w.clone()
    return out
