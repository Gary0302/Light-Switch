#!/usr/bin/env python
"""RL phase 0: how often do the dense and EHWS models solve GSM8K and MBPP before any RL?

GRPO learns only from groups in which some samples succeed and some fail, so besides greedy
accuracy this reports, at each sampling temperature, pass@k and the share of "mixed" groups
(0 < correct < k). Those decide whether RL can start from the model directly or needs warm-up.

  python scripts/rl_probe.py --model ikimyaii/GatedDeltaNet-1.3B-semi-structured-EHWS-50pct --label ehws50 \
      --out results/rl-probe --task gsm8k
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lightswitch import tasks  # noqa: E402
from lightswitch.generate import generate  # noqa: E402
from lightswitch.model import load_model, mask_stats, masks_from_zeros  # noqa: E402


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def check_padding(model, tok, probs, n=6, max_new=48) -> dict:
    """Greedy ids for n prompts, one at a time vs. one left-padded batch."""
    prompts = [p.prompt for p in probs[:n]]
    single = generate(model, tok, prompts, max_new, 0.0, batch_size=1, log=lambda *a: None)
    batch = generate(model, tok, prompts, max_new, 0.0, batch_size=n, log=lambda *a: None)
    same, first_diff = 0, []
    for s, b in zip(single, batch):
        same += s["ids"] == b["ids"]
        d = next((i for i, (x, y) in enumerate(zip(s["ids"], b["ids"])) if x != y), min(len(s["ids"]), len(b["ids"])))
        first_diff.append(d)
    return dict(n=n, identical=same, first_diff_at=first_diff, max_new=max_new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", choices=["gsm8k", "mbpp"], required=True)
    ap.add_argument("--n-greedy", type=int, default=-1, help="-1 = whole test split")
    ap.add_argument("--n-sample", type=int, default=128)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--temps", type=float, nargs="*", default=[0.7, 1.0])
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--n-shot", type=int, default=8, help="GSM8K shots (MBPP always uses its 3)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.label}-{a.task}.json"
    assert not path.exists(), f"{path} exists"
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)

    model = load_model(a.model, dev, torch.bfloat16)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    st = mask_stats(masks_from_zeros(model))
    log(f"model {a.model}: target linears kept {st['kept_frac']:.4f} (nonzero share), "
        f"tokenizer bos={tok.bos_token_id} eos={tok.eos_token_id}")

    probs = tasks.load_problems(a.task, "test", a.n_shot)
    n_all = len(probs)
    probs, dropped = tasks.fit_length(probs, tok, 2048 - a.max_new)
    n_tok = [len(tok(p.prompt).input_ids) for p in probs]
    log(f"{a.task}: {len(probs)} of {n_all} test problems fit 2,048 tokens with {a.max_new} new "
        f"(dropped {dropped}), prompt tokens {min(n_tok)}-{max(n_tok)}")

    res = dict(model=a.model, label=a.label, task=a.task, args=vars(a), kept_frac=st["kept_frac"],
               prompt_tokens=[min(n_tok), max(n_tok)], n_test=n_all, dropped_too_long=dropped)
    res["padding_check"] = check_padding(model, tok, probs)
    log(f"padding check: {res['padding_check']}")

    # ---- greedy
    g = probs if a.n_greedy < 0 else probs[: a.n_greedy]
    t0 = time.time()
    outs = generate(model, tok, [p.prompt for p in g], a.max_new, 0.0, stop=g[0].stop, batch_size=a.batch_size,
                    seed=a.seed, log=log)
    gen_s = time.time() - t0
    scores = tasks.score_many(list(zip(g, [o["text"] for o in outs])))
    acc = sum(s["reward"] for s in scores) / len(g)
    summ = dict(n=len(g), acc=acc, gen_s=round(gen_s, 1), tok_s=round(sum(o["n_new"] for o in outs) / gen_s, 1),
                mean_new=sum(o["n_new"] for o in outs) / len(g), unstopped=sum(not o["stopped"] for o in outs) / len(g))
    if a.task == "gsm8k":
        summ["acc_flex"] = sum(s["flex"] for s in scores) / len(g)
        summ["has_answer_line"] = sum(s["pred"] is not None for s in scores) / len(g)
    res["greedy"] = summ
    res["greedy_records"] = [dict(pid=p.pid, reward=s["reward"], **({"text": o["text"]} if i < 60 else {}))
                             for i, (p, o, s) in enumerate(zip(g, outs, scores))]
    log(f"greedy: {summ}")
    for p, o, s in list(zip(g, outs, scores))[:2]:
        log(f"--- example {p.pid} reward={s['reward']}\n{o['text'][:600]}\n---")

    # ---- sampling: k per problem at each temperature
    sp = probs[: a.n_sample]
    res["sampled"] = {}
    for T in a.temps:
        t0 = time.time()
        rep = [p for p in sp for _ in range(a.k)]
        outs = generate(model, tok, [p.prompt for p in rep], a.max_new, T, stop=sp[0].stop, batch_size=a.batch_size,
                        seed=a.seed + 1, log=log)
        gen_s = time.time() - t0
        scores = tasks.score_many(list(zip(rep, [o["text"] for o in outs])))
        per = []
        for j, p in enumerate(sp):
            r = [scores[j * a.k + i]["reward"] for i in range(a.k)]
            per.append(dict(pid=p.pid, correct=int(sum(r)),
                            **({"example": outs[j * a.k]["text"]} if j < 10 else {})))
        c = [x["correct"] for x in per]
        summ = dict(T=T, n=len(sp), k=a.k, mean_reward=sum(c) / (len(sp) * a.k),
                    **{f"pass@{kk}": sum(pass_at_k(a.k, ci, kk) for ci in c) / len(sp) for kk in (1, 4, a.k)},
                    frac_mixed=sum(0 < ci < a.k for ci in c) / len(sp), frac_all_wrong=sum(ci == 0 for ci in c) / len(sp),
                    gen_s=round(gen_s, 1), tok_s=round(sum(o["n_new"] for o in outs) / gen_s, 1),
                    mean_new=sum(o["n_new"] for o in outs) / len(rep),
                    unstopped=sum(not o["stopped"] for o in outs) / len(rep))
        res["sampled"][str(T)] = dict(summary=summ, per_problem=per)
        log(f"sampled T={T}: {summ}")

    path.write_text(json.dumps(res, indent=1))
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
