# Idea 1: train the free slots of a 2:4 sparse model

Status: pipeline built and checked on CPU (Mac, small sizes). GPU smoke test on
Anvil next, then the three training arms. No real results yet.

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
