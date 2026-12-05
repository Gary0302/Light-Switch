#!/usr/bin/env python
"""Train one specialist (math or code) in its half of the EHWS model's free slots: SFT warm-up, then GRPO.

The core (EHWS nonzeros) and the other domain's half stay bit-identical; this script checks that at
the end with sha256 digests. Evaluation is zero-shot (the warm-up teaches the answer format).

  python scripts/rl_train.py --domain math --out /scratch/rl-math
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
from lightswitch.model import fill_free_slots, load_model, mask_stats, masks_from_zeros  # noqa: E402

EHWS50 = "ikimyaii/GatedDeltaNet-1.3B-semi-structured-EHWS-50pct"
DENSE = "m-a-p/1.3B-100B-GatedDeltaNet-pure"


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sparse-model", default=EHWS50)
    ap.add_argument("--dense-model", default=DENSE)
    ap.add_argument("--domain", choices=list(rl.DOMAINS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", choices=["zero", "orig"], default="zero",
                    help="private slots start at 0 (policy = EHWS) or at the dense model's pruned values")
    ap.add_argument("--train-split", default=None, help="default: gsm8k train, mbpp train+validation")
    ap.add_argument("--sft-epochs", type=float, default=2.0)
    ap.add_argument("--sft-lr", type=float, default=1e-4)
    ap.add_argument("--sft-batch", type=int, default=32)
    ap.add_argument("--tok-budget", type=int, default=3072, help="max padded tokens per micro-batch (memory)")
    ap.add_argument("--sft-max-steps", type=int, default=None)
    ap.add_argument("--grpo-steps", type=int, default=200)
    ap.add_argument("--grpo-prompts", type=int, default=32)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--grpo-lr", type=float, default=2e-6)
    ap.add_argument("--grpo-warmup", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--gen-bs", type=int, default=64)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-n", type=int, default=256, help="test problems for the periodic evals")
    ap.add_argument("--final-eval-n", type=int, default=-1, help="-1 = whole test split")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--code-extra", choices=["none", "oss"], default="oss",
                    help="code SFT: add self-oss-instruct (instruction -> python, MBPP prompt style, ~50k)")
    ap.add_argument("--mbpp-repeat", type=int, default=5, help="code SFT: repeat the 464 MBPP pairs this often")
    ap.add_argument("--save-delta", action="store_true", help="save the private slots' values (fp32)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_path, log_path = out / "result.json", out / "train_log.jsonl"
    assert not res_path.exists(), f"{res_path} exists"
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    task = rl.DOMAINS[a.domain]
    other_domain = next(d for d in rl.DOMAINS if d != a.domain)
    cross = rl.DOMAINS[other_domain]
    split = a.train_split or ("train" if task == "gsm8k" else "train+validation")
    res = dict(args=vars(a), task=task, cross_task=cross)

    model = load_model(a.sparse_model, dev, torch.float32)
    keep = masks_from_zeros(model)
    res["mask"] = {k: v for k, v in mask_stats(keep).items() if not isinstance(v, (list, dict))}
    parts = rl.split_free_slots(keep)
    private, other = parts[a.domain], parts[other_domain]
    d0 = dict(core=rl.digest(model, keep), private=rl.digest(model, private), other=rl.digest(model, other))
    log(f"core {d0['core']}, {a.domain} slots {d0['private']}, {other_domain} slots {d0['other']}")
    assert d0["private"]["nonzero"] == 0 and d0["other"]["nonzero"] == 0, "free slots are not all zero"
    if a.init == "orig":
        fill_free_slots(model, {n: ~m for n, m in private.items()}, a.dense_model)
        d0["private_init"] = rl.digest(model, private)
        log(f"private slots filled from {a.dense_model}: {d0['private_init']}")
    res["digest_start"] = d0

    gen_model = load_model(a.sparse_model, dev, torch.bfloat16)
    rl.sync_weights(model, gen_model)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.sparse_model)
    lim = 2048 - a.max_new
    test_own, drop_own = tasks.fit_length(tasks.load_problems(task, "test", n_shot=0, mbpp_shots=0), tok, lim)
    test_cross, drop_cross = tasks.fit_length(tasks.load_problems(cross, "test", n_shot=0, mbpp_shots=0), tok, lim)
    res["dropped_too_long"] = {task: drop_own, cross: drop_cross}

    def ev(probs, n, examples=3):
        return rl.evaluate(gen_model, tok, probs if n < 0 else probs[:n], max_new=a.max_new, gen_bs=a.gen_bs,
                           n_examples=examples)

    def show(name, e):
        log(f"{name}: " + json.dumps({k: v for k, v in e.items() if k != "examples"}))
        for x in e.get("examples", [])[:1]:
            log(f"  example {x['pid']} reward={x['reward']}:\n{x['text'][:400]}")

    res["eval_start"] = ev(test_own, a.eval_n)
    show("start (zero-shot)", res["eval_start"])

    params, hooks = rl.setup_private(model, private)
    amp = torch.bfloat16
    if a.sft_epochs > 0:
        pairs = tasks.sft_pairs(task, tasks.load_rows(task, split))
        if task == "mbpp":
            pairs = pairs * a.mbpp_repeat
            if a.code_extra == "oss":
                oss = tasks.oss_sft_pairs()
                res["sft_data"] = dict(mbpp=len(pairs), oss=len(oss))
                log(f"code SFT data: {len(pairs)} MBPP pairs ({a.mbpp_repeat}x) + {len(oss)} self-oss-instruct pairs")
                pairs = pairs + oss
        res["sft"] = rl.sft(model, params, tok, pairs, epochs=a.sft_epochs, lr=a.sft_lr, batch=a.sft_batch,
                            tok_budget=a.tok_budget, warmup_frac=0.05, clip=a.clip, seed=a.seed, amp_dtype=amp, log=log,
                            log_path=log_path, max_steps=a.sft_max_steps)
        rl.sync_weights(model, gen_model)
        res["eval_after_sft"] = ev(test_own, a.eval_n)
        show("after SFT", res["eval_after_sft"])

    if a.grpo_steps > 0:
        probs, drop_train = tasks.fit_length(tasks.load_problems(task, split, n_shot=0, mbpp_shots=0), tok, lim)
        res["dropped_too_long"]["train"] = drop_train
        res["grpo"] = rl.grpo(model, gen_model, params, tok, probs, steps=a.grpo_steps, prompts_per_step=a.grpo_prompts,
                              k=a.k, lr=a.grpo_lr, temperature=a.temperature, max_new=a.max_new, tok_budget=a.tok_budget,
                              clip=a.clip, seed=a.seed, amp_dtype=amp, gen_bs=a.gen_bs, log=log, log_path=log_path,
                              eval_fn=lambda: ev(test_own, a.eval_n, examples=0), eval_every=a.eval_every,
                              warmup=a.grpo_warmup)
    for h in hooks:
        h.remove()

    res["final_own"] = ev(test_own, a.final_eval_n)
    show(f"final {task} (switch {a.domain} ON)", res["final_own"])
    res["final_cross"] = ev(test_cross, a.final_eval_n)
    show(f"final {cross} (switch {a.domain} ON, cross-domain)", res["final_cross"])

    d1 = dict(core=rl.digest(model, keep), private=rl.digest(model, private), other=rl.digest(model, other))
    res["digest_end"] = d1
    res["switch_check"] = dict(core_bit_identical=d1["core"]["sha"] == d0["core"]["sha"],
                               other_half_bit_identical=d1["other"]["sha"] == d0["other"]["sha"],
                               other_half_nonzero=d1["other"]["nonzero"],
                               private_nonzero_frac=d1["private"]["nonzero"] / d1["private"]["n"])
    log(f"switch check: {res['switch_check']}")
    if a.save_delta:
        from lightswitch.model import target_linears

        lin = target_linears(model)
        torch.save({n: lin[n].weight.detach()[m.to(dev)].cpu() for n, m in private.items()},
                   out / f"delta-{a.domain}.pt")
    res_path.write_text(json.dumps(res, indent=1))
    log(f"wrote {res_path}")


if __name__ == "__main__":
    main()
