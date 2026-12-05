#!/usr/bin/env python
"""Every switch of one weight tensor on GSM8K and MBPP (zero-shot, greedy, whole test splits).

Loads the EHWS model, writes the math and code runs' private-slot values (rl_train.py --save-delta)
into their halves of the free slots, and evaluates OFF (= EHWS), math, code and both. OFF is checked
to be bit-identical to the loaded EHWS checkpoint.

  python scripts/rl_switch_eval.py --delta-math /scratch/rl-math/delta-math.pt \
      --delta-code /scratch/rl-code/delta-code.pt --out /scratch/switch.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lightswitch import rl, tasks  # noqa: E402
from lightswitch.model import load_model, masks_from_zeros, target_linears  # noqa: E402


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sparse-model", default="ikimyaii/GatedDeltaNet-1.3B-semi-structured-EHWS-50pct")
    ap.add_argument("--delta-math", required=True)
    ap.add_argument("--delta-code", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=-1)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--gen-bs", type=int, default=64)
    a = ap.parse_args()
    assert not Path(a.out).exists(), a.out
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.sparse_model)
    model = load_model(a.sparse_model, "cuda", torch.bfloat16)
    keep = masks_from_zeros(model)
    parts = rl.split_free_slots(keep)
    all_pos = {n: torch.ones_like(k) for n, k in keep.items()}
    ehws = rl.digest(model, all_pos)
    deltas = {"math": torch.load(a.delta_math), "code": torch.load(a.delta_code)}
    lin = target_linears(model)

    @torch.no_grad()
    def set_switch(on: set):
        for d in rl.DOMAINS:
            for n, m in parts[d].items():
                w = lin[n].weight
                mm = m.to(w.device)
                w[mm] = deltas[d][n].to(w.device, w.dtype) if d in on else 0

    lim = 2048 - a.max_new
    probs = {t: tasks.fit_length(tasks.load_problems(t, "test", n_shot=0, mbpp_shots=0), tok, lim)[0]
             for t in ("gsm8k", "mbpp")}
    if a.n > 0:
        probs = {t: p[: a.n] for t, p in probs.items()}
    res = dict(args=vars(a), ehws_digest=ehws, table={})
    for name, on in [("off", set()), ("math", {"math"}), ("code", {"code"}), ("both", {"math", "code"})]:
        set_switch(on)
        if name == "off":
            res["off_bit_identical_to_ehws"] = rl.digest(model, all_pos)["sha"] == ehws["sha"]
            log(f"OFF bit-identical to EHWS: {res['off_bit_identical_to_ehws']}")
        row = {}
        for t, p in probs.items():
            e = rl.evaluate(model, tok, p, max_new=a.max_new, gen_bs=a.gen_bs, n_examples=2)
            row[t] = e
            log(f"switch {name:5s} {t}: acc {e['acc']:.4f} (n={e['n']}, mean_new {e['mean_new']:.0f}, "
                f"unstopped {e['unstopped']:.2f})")
        res["table"][name] = row
    set_switch(set())
    res["off_bit_identical_after"] = rl.digest(model, all_pos)["sha"] == ehws["sha"]
    Path(a.out).write_text(json.dumps(res, indent=1))
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
