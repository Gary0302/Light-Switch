# Idea 1: train the free slots of a 2:4 sparse model

Status (2026-11-29): first full run done (three arms, one seed, one learning
rate, 100M C4 tokens each, NRP RTX 3090s). Results below.

## Results (2026-11-29)

Qwen3.5-0.8B-Base, Wanda 2:4 mask sha256 `3f3a0dfee9c6e249…` (identical in all
three Jobs and in the smoke), 99,942,400 C4 training tokens per arm (1,525
steps × 65,536), lr 5e-5, seed 0. Perplexity on the full WikiText-2 test set
(145 × 2048) and 256 × 2048 tokens of C4 validation.

| Run | Switch | WikiText-2 PPL | C4 PPL | Kept weights bit-identical |
|---|---|---|---|---|
| dense (original) | – | 13.123 | 19.971 | – |
| sparse (Wanda 2:4) | – | 76.534 | 100.111 | – |
| `init0` | ON | 18.235 | 22.793 | yes |
| `init0` | OFF | 76.534 | 100.111 | yes |
| `initorig` | ON | **13.917** | **19.231** | yes |
| `initorig` | OFF | 76.534 | 100.111 | yes |
| `fullft` (control) | ON | 14.764 | 19.356 | no |
| `fullft` (control) | OFF | 58.773 | 73.549 | no |

Training loss at the same steps (every arm sees the same batches in the same
order):

| Step | `init0` | `initorig` | `fullft` |
|---|---|---|---|
| 100 | 3.452 | 3.045 | 3.108 |
| 500 | 3.210 | 2.984 | 3.047 |
| 1000 | 3.142 | 2.964 | 2.994 |
| 1500 | 3.069 | 2.904 | 2.913 |

What this shows:

- **The switch works.** For both free-slot arms every kept weight is
  bit-identical after 1,525 steps, and switching OFF reproduces the sparse
  model's perplexity exactly (76.534 / 100.111). One tensor really holds the
  sparse model and a trained dense model.
- **From zero (`init0`), the free slots rebuild most of the gap.** ON goes from
  the sparse 76.5 / 100.1 to 18.2 / 22.8: 92 % of the WikiText-2 gap and 96 % of
  the C4 gap to the original dense model are closed. It is still 39 % (WikiText-2)
  and 14 % (C4) worse than the original dense model. Its loss was still falling
  at the end with the learning rate already at its 10 % floor, so more tokens or
  a higher learning rate would likely help.
- **From the pruned values (`initorig`), ON is the best model of the run.** C4
  (the training distribution) improves 3.7 % over the original dense model
  (19.23 vs 19.97); WikiText-2 (out of distribution) gets 6.1 % worse
  (13.92 vs 13.12), the usual drift from continued training on C4.
- **Freezing half of the weights did not cost anything here; it helped.**
  `initorig` beats `fullft` on both sets (19.23 vs 19.36 on C4, 13.92 vs 14.76
  on WikiText-2) and drifts half as much on WikiText-2, with the same data,
  steps and learning rate. `fullft` trains twice as many weights at the same
  learning rate, so part of this may be the learning rate rather than the
  constraint.
- `fullft` OFF (kept positions of the fully trained model) is better than the
  original sparse model (58.8 / 73.5 vs 76.5 / 100.1), but it is a different
  model: there is no way back to the original sparse model.

Limits: one seed and one learning rate (no sweep), so differences of a few
percent between arms are not established. C4 is both the training and one of
the evaluation distributions. No downstream tasks yet, only perplexity. No
router yet: ON and OFF are evaluated as two whole models.

Runs: NRP Jobs `lightswitch-initorig-1129-r1` (uicnrp-fiona2, 5.3 h),
`lightswitch-init0-1129-r3` and `lightswitch-fullft-1129-r2`
(k8s-chase-ci-07, about 5 h each), all RTX 3090, torch 2.11.0+cu128,
transformers 5.24.1, flash-linear-attention 0.6.0, code commit `92fd972`.
Three earlier attempts were lost to a thermally throttled GPU and a node / CephFS
failure; see `nrp/task.yaml`.

## Question

Prune a model to 2:4 with Wanda. Freeze the kept weights and train only the
pruned (free) slots. Then the same weight tensor holds two models:

| Switch | Weights | Model |
|---|---|---|
| OFF | `M ⊙ W` | the sparse model, bit-for-bit unchanged |
| ON  | `M ⊙ W + (1−M) ⊙ Δ` | a dense model |

How good can ON get, and what does the starting value of `Δ` change?

## Setup

- Model: `Qwen/Qwen3.5-0.8B-Base`, loaded text-only (`Qwen3_5ForCausalLM`,
  752M parameters). Qwen3.5 mixes Gated DeltaNet (linear attention) blocks and
  full-attention blocks, 3:1.
- Pruned: every `nn.Linear` in the 24 decoder blocks (150 matrices, 497M
  weights), except the DeltaNet gate projections `in_proj_a` / `in_proj_b`
  (16 × 1024 each), which set the state decay and stay dense. Embeddings and the
  tied LM head are not pruned.
- Pruning: Wanda, 2:4 along the input dimension, 128 × 2048 C4 calibration
  tokens. Block i is calibrated on outputs of the already-pruned blocks
  0..i−1, like the reference code. The keep-mask is 2:4, so the free slots are
  2:4 as well.
- Training data: C4 `en` train shard 1 (calibration uses shard 0), docs joined
  with EOS, 2048-token sequences, one pass, same order for every arm.
- Objective: next-token cross-entropy.
- Optimizer: AdamW, β = (0.9, 0.95), weight decay 0, lr 5e-5, 5 % warmup, then
  cosine to 10 %; grad-norm clip 1.0; batch 32 × 2048 = 65,536 tokens per step;
  bf16 autocast with fp32 master weights. One learning rate and one seed for
  every arm.
- Eval: perplexity on non-overlapping 2048-token windows of WikiText-2 (raw,
  test) and the first 256 × 2048 tokens of C4 validation shard 0 (the
  SparseGPT / Wanda protocol).

## Arms

| Arm | Start of training | What trains |
|---|---|---|
| `dense` | original model | – (eval only) |
| `sparse` | Wanda 2:4 | – (eval only) |
| `init0` | `M ⊙ W0` (free slots = 0) | free slots only |
| `initorig` | `W0` (free slots = the pruned values) | free slots only |
| `fullft` | `W0` | every position of the same 150 matrices (control) |

Notes:

- With Wanda the kept weights are not modified, so `initorig` at step 0 is the
  original dense model. A dense model with a sparse OFF mode therefore exists
  for free; the question is whether training the free slots makes ON better
  (on the training distribution) without touching OFF.
- `init0` asks whether the free slots can be relearned from zero.
- `fullft` shows the cost of the constraint: same data, same steps, but the
  kept weights also move, so its OFF mode is no longer the sparse model.

## How freezing is made exact

The model stays a stock Hugging Face model. Each target weight gets a gradient
hook that zeroes the gradient on kept positions; AdamW runs with weight decay
0. An entry whose gradient is always 0 keeps Adam moments m = v = 0, so its
update is 0 / (√0 + ε) = 0. Clipping only rescales. After training,
`verify_switch` compares every kept weight with the pre-training copy, and the
OFF perplexity is recomputed; both must match the `sparse` arm exactly. Because
the model is a normal HF model, the same mechanism drops into TRL / vLLM for
the RL follow-up.

## Running

Local (CPU, tiny sizes) check:

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e .
P=".venv/bin/python scripts/idea1.py --work work/mac --seqlen 256 --device cpu"
$P download
$P prepare --n-calib 8 --train-tokens 200000 --c4-eval-windows 8
$P mask --calib-batch 4
$P --eval-max-windows 8 eval --mode dense
$P --eval-max-windows 8 eval --mode sparse
$P --eval-max-windows 8 train --arm init0 --tag _mac --max-steps 3 --micro-bs 1 --grad-accum 2
$P summary
```

Anvil (`ssh anvil`, account `cis261249-gpu`, everything under
`/anvil/scratch/x-fyang9/lightswitch`):

```bash
bash anvil/sync.sh                                   # on the Mac: copy code
ssh anvil 'bash /anvil/scratch/x-fyang9/lightswitch/code/anvil/setup_env.sh'   # once, login node
ssh anvil 'sbatch /anvil/scratch/x-fyang9/lightswitch/code/anvil/smoke.sbatch'  # gpu-debug, 30 min
# after the smoke job: one job per arm
ssh anvil 'cd /anvil/scratch/x-fyang9/lightswitch/code && for a in init0 initorig fullft; do sbatch --export=ALL,ARM=$a anvil/arm.sbatch; done'
```

## Local CPU check (2026-11-29)

Sizes: seqlen 256, 8 calibration sequences, 3 steps of 512 tokens. These
numbers only check the plumbing.

| Run | Switch | WikiText-2 PPL | C4 PPL |
|---|---|---|---|
| dense | – | 25.54 | 24.86 |
| sparse (2:4) | – | 129.95 | 129.44 |
| init0 | ON | 206.56 | 113.37 |
| init0 | OFF | 129.95 | 129.44 |
| initorig | ON | 47.92 | 35.59 |
| initorig | OFF | 129.95 | 129.44 |
| fullft | ON | 178.25 | 93.33 |
| fullft | OFF | 320.63 | 248.18 |

- Mask: 150 matrices, 248,512,512 of 497,025,024 weights kept (exactly 50 %),
  every group of 4 has 2 kept.
- `init0` and `initorig`: every kept weight is bit-identical after training,
  and OFF perplexity equals `sparse` exactly. `fullft` OFF is far worse than
  `sparse`, which is what the freeze avoids.
- Three noisy 512-token steps at lr 1e-4 without warmup pushed `initorig` ON
  from the dense 25.5 to 47.9, so the production default became lr 5e-5 with
  65k-token steps and 5 % warmup.

## GPU smoke on Anvil (2026-11-29)

Slurm job 22466138 (`anvil/smoke.sbatch`, gpu-debug), one A100-SXM4-40GB on
g009, driver 615.71, same software pins. It waited about 12 h in the queue and
ran 8 min 54 s (about 0.15 SU). `SMOKE_OK`.

- Mask sha256 `3f3a0dfee9c6e249…`, identical to every NRP 3090 Job.
- Dense 13.123 / 19.971 (identical); sparse 76.539 / 100.116 (3090: 76.534 /
  100.111; bf16 numerics differ slightly across GPUs, the mask does not).
- Switch check passes for `init0` and `initorig`; OFF matches across both arms.
- Throughput at micro-batch 2 × 4: about 12,350 tokens/s (2.4× a 3090), peak
  26.1 GB, so one 100M-token arm takes about 2.3 h on an A100.

## GPU smoke on NRP (2026-11-29)

Job `lightswitch-smoke3090-1129-r2` (`nrp/smoke-3090-job.yaml`), one RTX 3090
(24 GB) on `suncave-3`, torch 2.11.0+cu128, transformers 5.24.1,
flash-linear-attention 0.6.0, code at commit `92fd972`. Real calibration (128 ×
2048) and full eval sets; 5M training tokens; each arm 8 steps of 16,384 tokens
(micro-batch 1 × 8), lr 5e-5. Wall time 13 min. Smoke numbers, not results.

| Run | Switch | WikiText-2 PPL | C4 PPL | Eval windows |
|---|---|---|---|---|
| dense | – | 13.123 | 19.971 | all (145 / 256) |
| sparse (Wanda 2:4) | – | 76.534 | 100.111 | all |
| init0, 8 steps | ON | 34.347 | 49.140 | first 16 |
| init0, 8 steps | OFF | 66.191 | 105.946 | first 16 |
| initorig, 8 steps | ON | 13.638 | 21.325 | first 16 |
| initorig, 8 steps | OFF | 66.191 | 105.946 | first 16 |
| fullft, 8 steps | ON | 16.096 | 24.525 | first 16 |
| fullft, 8 steps | OFF | 66.243 | 97.390 | first 16 |

- Mask: 248,512,512 of 497,025,024 kept, sha256 `3f3a0dfee9c6e249…`.
- `init0` and `initorig` are two separately trained models with different
  free-slot values, yet their OFF perplexities match to every printed digit:
  OFF is the sparse model. `fullft` OFF differs, because its kept weights moved.
- The OFF rows use the first 16 windows only, so they differ from the
  full-eval `sparse` row.
- Throughput on the 3090 at micro-batch 1: about 5,100 tokens/s, peak 18.2 GB.
  Micro-batch 2 ran out of memory on 24 GB (22.4 GB after step 1, then a
  further 1.9 GB request), so 24 GB cards use micro-batch 1 × accumulation 32;
  a 40 GB A100 takes the default 2 × 16. Same 65,536 tokens per step either way.
- Wanda 2:4 with full calibration took 3.2 min; a full dense or sparse eval
  about 75 s.
- Infrastructure fixes found by the smoke: Triton needs a C compiler at the
  first kernel launch (the slim image had none), and the Job's `step` helper
  now checks exit codes explicitly.
