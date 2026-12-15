#!/usr/bin/env python
"""Idea 1 pipeline: take a sparse model, train only the free slots, compare.

Stages (each writes its output under --work and is skipped if already done):

  download   fetch raw C4 / WikiText files into the HF cache (needs internet)
  prepare    tokenize calibration, training and eval sets      -> work/data/
  mask       keep-mask                                          -> work/mask.pt
  eval       perplexity of the dense or the sparse model        -> work/results/{dense,sparse}.json
  train      train one arm, verify the switch, eval ON and OFF  -> work/results/<arm>.json
  summary    print a table of everything in work/results/

Two ways to get the sparse model:

  default          prune --model to 2:4 with Wanda (mask = Wanda's choice).
  --sparse-model   use an already-pruned checkpoint (e.g. an EHWS model from
                   huggingface.co/ikimyaii). The mask is where its weights are
                   nonzero, training starts from its weights, and --model is
                   the dense model it was pruned from (the dense baseline, and
                   the free-slot values for the initorig / fullft arms).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from lightswitch import data as D
from lightswitch.evaluate import eval_suite
from lightswitch.model import (apply_keep, check_2of4, fill_free_noise, fill_free_slots, load_masks, load_model, mask_stats,
                               layer_index, masks_digest, masks_from_zeros, save_masks, snapshot, target_linears)
from lightswitch.train import ARMS, train, verify_switch
from lightswitch.wanda import wanda_nm

DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B-Base"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def device_and_amp(name: str):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(name)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return dev, torch.bfloat16
    return dev, None


def env_info(dev) -> dict:
    info = dict(host=platform.node(), torch=torch.__version__, python=platform.python_version(),
                slurm_job=os.environ.get("SLURM_JOB_ID"))
    import transformers
    info["transformers"] = transformers.__version__
    try:
        import fla  # noqa: F401
        info["fla"] = getattr(fla, "__version__", "yes")
    except Exception:
        info["fla"] = None
    if dev.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(dev)
    return info


def eval_precision(model, a, amp):
    """fp16: cast the model to float16, as ELSA's evaluation does. Otherwise keep bf16 autocast."""
    if a.eval_dtype == "fp16":
        model.half()
        return None
    return amp


def load_sparse(a, dev, minfo):
    """Load --sparse-model and check that its zeros are exactly the saved mask."""
    model = load_model(a.sparse_model, dev)
    digest = masks_digest(masks_from_zeros(model))
    assert digest == minfo["sha256"], f"{a.sparse_model} zeros {digest[:16]} != mask.pt {minfo['sha256'][:16]}"
    return model


def load_evals(data_dir: Path) -> dict[str, torch.Tensor]:
    return {"wikitext2": torch.load(data_dir / "eval_wikitext2.pt"), "c4": torch.load(data_dir / "eval_c4.pt")}


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)
    log(f"wrote {path}")


# ---------------------------------------------------------------- stages

def cmd_download(a):
    D.download_all(a.train_shards)


def cmd_prepare(a):
    from transformers import AutoTokenizer

    out = a.work / "data"
    if (out / "meta.json").exists() and not a.force:
        log(f"skip prepare: {out}/meta.json exists")
        return
    tok = AutoTokenizer.from_pretrained(a.model)
    D.prepare(out, tok, n_calib=a.n_calib, seqlen=a.seqlen, train_tokens=a.train_tokens,
              c4_eval_windows=a.c4_eval_windows, seed=a.seed, c4_eval_docs=a.c4_eval_docs)


def cmd_mask(a):
    path = a.work / "mask.pt"
    if path.exists() and not a.force:
        log(f"skip mask: {path} exists")
        return
    if a.sparse_model:
        model = load_model(a.sparse_model, "cpu")
        masks = masks_from_zeros(model)
        st = mask_stats(masks)
        assert 0 < st["kept_frac"] < 1, f"{a.sparse_model} has no zeros in its linears: {st}"
        meta = dict(model=a.model, sparse_model=a.sparse_model, method="nonzeros of the sparse checkpoint",
                    **st, env=env_info(torch.device("cpu")))
        digest = save_masks(masks, path, meta)
        log(f"mask from {a.sparse_model}: {len(masks)} linears, kept {st['kept']:,}/{st['total']:,} = "
            f"{st['kept_frac']:.4f} (per layer {st['min_layer_kept']:.4f}-{st['max_layer_kept']:.4f}), "
            f"rows uniform={st['rows_uniform']}, sha256 {digest[:16]}")
        return
    dev, amp = device_and_amp(a.device)
    model = load_model(a.model, dev)
    calib = torch.load(a.work / "data" / "calib.pt")
    log(f"wanda 2:4 on {calib.shape[0]} x {calib.shape[1]} calibration tokens, device={dev}")
    t0 = time.time()
    masks = wanda_nm(model, calib, n=2, m=4, batch_size=a.calib_batch, autocast_dtype=amp, log=log)
    assert all(check_2of4(m) for m in masks.values()), "mask is not 2:4"
    kept = sum(int(m.sum()) for m in masks.values())
    total = sum(m.numel() for m in masks.values())
    meta = dict(model=a.model, pattern="2:4", method="wanda", n_calib=int(calib.shape[0]),
                seqlen=int(calib.shape[1]), kept=kept, total=total, seconds=time.time() - t0, env=env_info(dev))
    digest = save_masks(masks, path, meta)
    log(f"mask: {len(masks)} linears, kept {kept:,}/{total:,} = {kept / total:.4f}, sha256 {digest[:16]}")


def cmd_eval(a):
    out = a.work / "results" / f"{a.mode}.json"
    if out.exists() and not a.force:
        log(f"skip eval: {out} exists")
        return
    dev, amp = device_and_amp(a.device)
    res = dict(mode=a.mode, model=a.model, eval_dtype=a.eval_dtype)
    if a.mode == "sparse":
        masks, minfo = load_masks(a.work / "mask.pt")
        if a.sparse_model:
            model = load_sparse(a, dev, minfo)
            res["sparse_model"] = a.sparse_model
        else:
            model = load_model(a.model, dev)
            apply_keep(model, masks)
        res["mask_sha256"] = minfo["sha256"]
    else:
        model = load_model(a.model, dev)
    amp = eval_precision(model, a, amp)
    t0 = time.time()
    res["ppl"] = eval_suite(model, load_evals(a.work / "data"), a.seqlen, batch_size=a.eval_batch,
                            max_windows=a.eval_max_windows, autocast_dtype=amp)
    res["eval_seconds"] = time.time() - t0
    res["env"] = env_info(dev)
    log(f"{a.mode}: " + fmt_ppl(res["ppl"]))
    write_json(out, res)


def cmd_train(a):
    out = a.work / "results" / f"{a.arm}{a.tag}.json"
    if out.exists() and not a.force:
        log(f"skip train: {out} exists")
        return
    dev, amp = device_and_amp(a.device)
    if a.train_seed is not None:  # --seed sits before the subcommand; this one can follow `train`
        a.seed = a.train_seed
    torch.manual_seed(a.seed)
    masks, minfo = load_masks(a.work / "mask.pt")
    if a.sparse_model:
        model = load_sparse(a, dev, minfo)  # free slots are 0: the init0 start
        if a.arm in ("initorig", "fullft"):
            fill_free_slots(model, masks, a.model)  # free slots <- the dense model's values
            log(f"free slots filled from {a.model}")
    else:
        model = load_model(a.model, dev)
    noise = None
    if a.arm == "initnoise":
        noise = fill_free_noise(model, masks, a.model, a.noise_scale, a.seed)
        log(f"free slots filled with noise: {noise}")
    original = snapshot(model, masks.keys())  # weights before any change (the start, or dense W0)
    train_tokens = np.load(a.work / "data" / "train.npy", mmap_mode="r")
    run_dir = a.work / "runs" / f"{a.arm}{a.tag}"
    run_dir.mkdir(parents=True, exist_ok=True)

    res = dict(arm=a.arm, model=a.model, sparse_model=a.sparse_model, eval_dtype=a.eval_dtype,
               mask_sha256=minfo["sha256"],
               hparams=dict(lr=a.lr, micro_bs=a.micro_bs, grad_accum=a.grad_accum, seqlen=a.seqlen,
                            max_steps=a.max_steps, warmup_frac=a.warmup_frac, clip=a.clip, seed=a.seed,
                            grad_ckpt=a.grad_ckpt), noise=noise)
    if a.max_steps == 0:  # no-training baseline: the starting point itself, switched ON and OFF
        res["train"] = dict(arm=a.arm, steps=0, tokens=0, trainable=0, train_seconds=0.0)
        log("max-steps 0: no training, evaluating the starting point")
    else:
        res["train"] = train(model, masks, a.arm, train_tokens, seqlen=a.seqlen, micro_bs=a.micro_bs,
                             grad_accum=a.grad_accum, lr=a.lr, max_steps=a.max_steps, warmup_frac=a.warmup_frac,
                             clip=a.clip, seed=a.seed, log_path=run_dir / "train_log.jsonl", autocast_dtype=amp,
                             grad_ckpt=a.grad_ckpt, log_every=a.log_every, log=log)
    res["verify"] = verify_switch(model, masks, original)
    log(f"verify: {res['verify']}")
    del original

    if a.save_weights:  # in the training dtype, before any cast for evaluation
        lin = target_linears(model)
        torch.save({n: lin[n].weight.detach().cpu() for n in masks}, run_dir / "linears_on.pt")
        log(f"saved ON linears to {run_dir / 'linears_on.pt'}")
    evals = load_evals(a.work / "data")
    amp = eval_precision(model, a, amp)
    ekw = dict(batch_size=a.eval_batch, max_windows=a.eval_max_windows, autocast_dtype=amp)
    on_weights = snapshot_on(model, masks) if a.partial_evals else None
    res["ppl_on"] = eval_suite(model, evals, a.seqlen, **ekw)
    log("ON : " + fmt_ppl(res["ppl_on"]))
    apply_keep(model, masks)  # switch OFF
    res["ppl_off"] = eval_suite(model, evals, a.seqlen, **ekw)
    log("OFF: " + fmt_ppl(res["ppl_off"]))
    res["env"] = env_info(dev)
    write_json(out, res)  # the main result is on disk before the optional extra evals run

    if on_weights is not None:
        try:
            res["ppl_partial"] = partial_evals(model, masks, on_weights, evals, a.seqlen, ekw)
        except Exception as e:  # an extra eval must never cost the main result
            log(f"partial evals failed: {type(e).__name__}: {e}")
            res["ppl_partial_error"] = f"{type(e).__name__}: {e}"
        write_json(out, res)


def partial_groups(names) -> dict[str, list[str]]:
    """Subsets of the pruned linears to switch ON alone: by block type and by depth."""
    names = list(names)
    layers = sorted({layer_index(n) for n in names})
    mid = layers[len(layers) // 2]
    groups = {"attn": [n for n in names if ".attn." in n], "mlp": [n for n in names if ".mlp." in n],
              "first_half": [n for n in names if layer_index(n) < mid],
              "second_half": [n for n in names if layer_index(n) >= mid]}
    if sorted(groups["attn"] + groups["mlp"]) != sorted(names):  # names not as expected: skip that split
        log("partial evals: attn/mlp names do not partition the linears; skipping that split")
        del groups["attn"], groups["mlp"]
    return groups


@torch.no_grad()
def snapshot_on(model, masks) -> dict[str, torch.Tensor]:
    lin = target_linears(model)
    return {n: lin[n].weight.detach().to("cpu", copy=True) for n in masks}


@torch.no_grad()
def partial_evals(model, masks, on_weights, evals, seqlen, ekw) -> dict:
    """Switch ON only one group of linears (the rest OFF) and evaluate each group."""
    lin = target_linears(model)
    out = {}
    for g, members in partial_groups(masks.keys()).items():
        for n in masks:
            lin[n].weight.copy_(on_weights[n].to(lin[n].weight.device))
        on_set = set(members)
        apply_keep(model, {n: m for n, m in masks.items() if n not in on_set})
        out[g] = dict(n_linears=len(members), ppl=eval_suite(model, evals, seqlen, **ekw))
        log(f"ON only {g} ({len(members)} linears): " + fmt_ppl(out[g]["ppl"]))
    apply_keep(model, masks)
    return out


def fmt_ppl(ppl: dict) -> str:
    return ", ".join(f"{k} ppl={v['ppl']:.3f} (elsa {v['ppl_elsa']:.3f})" if "ppl_elsa" in v else f"{k} ppl={v['ppl']:.3f}"
                     for k, v in ppl.items())


def cmd_summary(a):
    rows = []
    for p in sorted((a.work / "results").glob("*.json")):
        r = json.loads(p.read_text())
        name = p.stem
        if "ppl" in r:
            rows.append((name, "-", r["ppl"]))
        else:
            rows.append((name, "ON", r["ppl_on"]))
            rows.append((name, "OFF", r["ppl_off"]))
    keys = sorted({k for _, _, ppl in rows for k in ppl})
    print(f"{'run':<16}{'switch':<8}" + "".join(f"{k + ' ' + a.metric:>20}" for k in keys))
    for name, sw, ppl in rows:
        print(f"{name:<16}{sw:<8}" + "".join(f"{ppl[k].get(a.metric, float('nan')):>20.3f}" if k in ppl else f"{'':>20}"
                                             for k in keys))
    for p in sorted((a.work / "results").glob("*.json")):
        r = json.loads(p.read_text())
        if "verify" in r:
            v, t = r["verify"], r["train"]
            print(f"{p.stem}: kept bit-identical={v['kept_bitwise_unchanged']}, free slots nonzero="
                  f"{v['free_nonzero_frac']:.3f}, tokens={t['tokens']:,}, {t['train_seconds'] / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--model", default=DEFAULT_MODEL, help="the dense model")
    ap.add_argument("--sparse-model", default=None,
                    help="an already-pruned checkpoint of --model; its zeros define the mask (no Wanda)")
    ap.add_argument("--eval-dtype", choices=["bf16-autocast", "fp16"], default="bf16-autocast",
                    help="fp16 casts the model to float16 for evaluation, as ELSA / EHWS do")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval-batch", type=int, default=4)
    ap.add_argument("--eval-max-windows", type=int, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("download"); s.add_argument("--train-shards", type=int, default=1)
    s = sub.add_parser("prepare")
    s.add_argument("--n-calib", type=int, default=128)
    s.add_argument("--train-tokens", type=int, default=50_000_000)
    s.add_argument("--c4-eval-windows", type=int, default=256)
    s.add_argument("--c4-eval-docs", type=int, default=None, help="1100 = ELSA / Wanda's exact C4 eval set")
    s = sub.add_parser("mask"); s.add_argument("--calib-batch", type=int, default=8)
    s = sub.add_parser("eval"); s.add_argument("--mode", choices=["dense", "sparse"], required=True)
    s = sub.add_parser("train")
    s.add_argument("--arm", choices=ARMS, required=True)
    s.add_argument("--tag", default="", help="suffix for the result name, e.g. _smoke")
    s.add_argument("--lr", type=float, default=5e-5)
    s.add_argument("--micro-bs", type=int, default=2)
    s.add_argument("--grad-accum", type=int, default=16)
    s.add_argument("--max-steps", type=int, default=None)
    s.add_argument("--warmup-frac", type=float, default=0.05)
    s.add_argument("--clip", type=float, default=1.0)
    s.add_argument("--grad-ckpt", action="store_true", help="activation checkpointing in the decoder")
    s.add_argument("--log-every", type=int, default=10)
    s.add_argument("--save-weights", action="store_true")
    s.add_argument("--train-seed", type=int, default=None, help="overrides the top-level --seed for this run")
    s.add_argument("--partial-evals", action="store_true",
                   help="after ON/OFF, also evaluate with only attn / mlp / first half / second half switched ON")
    s.add_argument("--noise-scale", type=float, default=1.0,
                   help="initnoise: noise RMS per row = this x RMS of the dense values pruned from that row")
    s = sub.add_parser("summary"); s.add_argument("--metric", choices=["ppl", "ppl_elsa"], default="ppl")

    a = ap.parse_args()
    {"download": cmd_download, "prepare": cmd_prepare, "mask": cmd_mask, "eval": cmd_eval,
     "train": cmd_train, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
