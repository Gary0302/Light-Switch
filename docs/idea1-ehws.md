# Idea 1 on the EHWS sparse models

Idea 1 (README) asks: freeze a sparse model, train only its zero positions (the reverse
mask), and see what the dense "switch ON" model gains while "switch OFF" stays the sparse
model bit for bit. The first run (`docs/idea1.md`) pruned Qwen3.5-0.8B with Wanda 2:4. This
run starts instead from the collaborator's **EHWS** models (`EHWS_Results_Final.docx`,
checkpoints at huggingface.co/ikimyaii), which are much better sparse models to begin with.

## Setup

| | |
|---|---|
| Sparse model (switch OFF) | `ikimyaii/GatedDeltaNet-1.3B-semi-structured-EHWS-50pct` |
| Dense model it came from | `m-a-p/1.3B-100B-GatedDeltaNet-pure` |
| Second, smaller pair | `ikimyaii/GatedDeltaNet-340M-semi-structured-EHWS-ALPS_phase1-50pct` / `m-a-p/340M-20B-GatedDeltaNet-pure-baseline` |
| Mask | where the EHWS checkpoint is nonzero: 240 linears (q, k, v, a, b, g, o, gate, up, down in 24 blocks), exactly 50 % kept, the same count in every row. Row-wise, not 2:4. |
| Frozen | every kept weight, plus everything outside those linears (embeddings, lm_head, norms, conv). |
| Training data | C4 train shards 1+ (EHWS trained on shard 0), 100M tokens, one pass |
| Recipe | same as the Qwen run: AdamW (0.9, 0.95), weight decay 0, lr 5e-5, 5 % warmup, cosine to 10 %, clip 1.0, 65,536 tokens per step, bf16 autocast, fp32 weights, seed 0 |
| Evaluation | ELSA's protocol, as in the EHWS document: model cast to fp16, WikiText-2 test, C4 = first 1,100 validation docs, 2048-token windows, PPL = exp(NLL sum / (windows × 2048)) |

Arms (same names as the Qwen run):

| Arm | Free slots start at | What trains |
|---|---|---|
| `init0` | 0 (the EHWS checkpoint as is) | free slots only |
| `initorig` | the dense model's values at those positions | free slots only |
| `initnoise` | zero-mean Gaussian noise; per row, RMS = scale x RMS of the dense values pruned from that row (scale 1.0 and 0.1) | free slots only |
| `fullft` (control) | as `initorig` | every position of the same linears, so there is no switch |

`initnoise` was Gary's question (2026-12-02): does starting the free slots from noise help?
At scale 1.0 the noise has the size of the pruned values, so `initnoise` vs `initorig` tells
whether the pruned values themselves matter or only their magnitude.

Note that EHWS refit and retrained the kept weights (and the norms, embeddings and lm_head),
so `initorig` at step 0 is not the dense model: it is EHWS's kept weights plus the dense
model's values in the free slots.

How to run:

```bash
# pre-pruned checkpoint instead of Wanda: --sparse-model; ELSA's eval: --eval-dtype fp16, --c4-eval-docs 1100
P="python scripts/idea1.py --work work-ehws --model m-a-p/1.3B-100B-GatedDeltaNet-pure \
   --sparse-model ikimyaii/GatedDeltaNet-1.3B-semi-structured-EHWS-50pct --eval-dtype fp16"
$P prepare --n-calib 0 --train-tokens 100000000 --c4-eval-docs 1100
$P mask                      # zeros of the checkpoint -> work-ehws/mask.pt
$P eval --mode dense; $P eval --mode sparse
$P train --arm init0 --micro-bs 1 --grad-accum 32
$P summary --metric ppl_elsa
```

Anvil: `anvil/ehws-setup.sh` (login node), then `sbatch --export=ALL,ARM=<arm> anvil/ehws-arm.sbatch`.
NRP (340M only): `nrp/ehws-arm-job.yaml`. Task and state file: `nrp/ehws-task.yaml`.

## Smoke (2026-12-02, NRP RTX 3090)

Our code reproduces the EHWS document under ELSA's protocol (WikiText-2 / C4):

| Model | Ours | EHWS document |
|---|---|---|
| Gated DeltaNet-1.3B dense | 10.307 / 13.759 | 10.31 / 13.76 |
| Gated DeltaNet-1.3B EHWS 50 % | 12.312 / 14.920 | 12.31 / 14.92 |
| Gated DeltaNet-340M dense | 16.428 / 19.936 | 16.42 / 19.94 |
| Gated DeltaNet-340M EHWS 50 % | 19.491 / 21.321 | 19.49 / 21.32 |

On the 340M model, 8 training steps per arm: `init0` and `initorig` kept every kept weight
bit-identical, and switching OFF gave 19.491 / 21.321 exactly; `fullft` changed the kept
weights, as it should. 340M trains at about 14,800 tokens/s on a 3090 (peak 11.7 GB). The
1.3B model does not fit 24 GB for training (fp32 weights, gradients and AdamW state are about
21 GB before activations), so it trains on Anvil A100s.

Log: `results/idea1-ehws-1202/nrp-smoke-r1/job.log` (Job `lightswitch-ehws-smoke-1202-r1`,
uicnrp-fiona2, commit `9e7c25c`, torch 2.11.0+cu128, transformers 5.24.1, fla 0.6.0).

## Results

All runs: one pass over 100M C4 tokens, lr 5e-5 unless noted, seed 0, ELSA-protocol perplexity
(WikiText-2 / C4, lower is better). One seed, so differences of a few percent are not established.

### Summary

Freeze the EHWS model, train only its zero positions starting from the values that were pruned
away (`initorig`): one weight tensor then holds the EHWS model (switch OFF, bit-for-bit) and a
model close to the dense one (switch ON). Gated DeltaNet-1.3B:

| EHWS sparsity | OFF = EHWS model | ON with `initorig` | share of the gap to dense closed | `fullft` ON (no switch) |
|---|---|---|---|---|
| 50 % | 12.312 / 14.920 | 11.611 / 13.898 | 35 % / 88 % | 11.647 / 13.697 |
| 80 % | 22.033 / 22.252 | 12.509 / 14.683 (lr 2e-4: 12.254 / 14.067) | 81 % / 89 % (83 % / 96 %) | 12.402 / 14.508 |
| 90 % | 37.667 / 32.785 | 13.339 / 15.377 | 89 % / 92 % | 13.173 / 15.169 |

Dense: 10.307 / 13.759. Starting the free slots from 0 (`init0`, the README's sketch) or from
noise recovers far less (13-40 % at 80-90 %); training every position (`fullft`) is at most 1.4 %
better than `initorig` and destroys the sparse model. The 340M model shows the same pattern.

### Gated DeltaNet-340M, EHWS 50 % (NRP RTX 3090, 2026-12-02)

| Run | Switch ON | Switch OFF | Kept weights bit-identical |
|---|---|---|---|
| dense (original) | 16.428 / 19.936 | – | – |
| EHWS 50 % (sparse) | – | 19.491 / 21.321 | – |
| `init0` | 19.657 / 20.640 | 19.491 / 21.321 | yes |
| `initorig` | **18.010** / 19.884 | 19.491 / 21.321 | yes |
| `initnoise`, scale 0.1 | 19.671 / 20.660 | 19.491 / 21.321 | yes |
| `initnoise`, scale 1.0 | 22.646 / 22.836 | 19.491 / 21.321 | yes |
| `fullft` (control) | 18.083 / **19.557** | 20.499 / 21.126 | no |

- The switch is exact: after 1,525 steps both free-slot arms switch OFF to the EHWS model's
  perplexity to the last digit.
- `initorig` is the best switchable model: it closes 48 % of the WikiText-2 gap to the dense
  model (19.49 -> 18.01) and is slightly below the dense model on C4 (19.88 vs 19.94; C4 is the
  training distribution). It matches the unconstrained `fullft` (better on WikiText-2, worse on
  C4) while keeping the EHWS model intact.
- `init0` gains on C4 (49 % of the gap) but is slightly worse than EHWS on WikiText-2
  (19.66 vs 19.49): starting the free slots from 0 and training on C4 alone mostly fits C4.
  EHWS itself was trained with a KD loss from the dense model; this run uses plain CE.

Logs: `results/idea1-ehws-1202/nrp-340m50-<arm>-r1/job.log` (each ends with the result JSON and
train log between `=== FILE` markers).

### Gated DeltaNet-340M, EHWS 80 % (NRP RTX 3090, 2026-12-03)

The OFF model keeps 20.01 % of each pruned linear (same count in every row); 80 % of the
positions are free slots.

| Run | Switch ON | Switch OFF | Kept weights bit-identical |
|---|---|---|---|
| dense (original) | 16.429 / 19.936 | – | – |
| EHWS 80 % (sparse) | – | 36.536 / 32.095 | – |
| `init0` | 33.301 / 28.322 | 36.536 / 32.095 | yes |
| `initorig` | **19.909** / 21.435 | 36.536 / 32.095 | yes |
| `initnoise`, scale 0.1 | 33.735 / 28.492 | 36.536 / 32.095 | yes |
| `initnoise`, scale 1.0 | 79.257 / 48.564 | 36.536 / 32.095 | yes |
| `fullft` (control) | **19.789** / **21.098** | 43.523 / 35.517 | no |

- `initorig` turns the 80 % EHWS model (36.5 / 32.1) into a 19.9 / 21.4 model in the same
  weights, closing 83 % (WikiText-2) and 88 % (C4) of the gap to the dense model, while the OFF
  switch still gives the EHWS model exactly.
- That is within 1 % (WikiText-2) and 2 % (C4) of `fullft`, which trains every position and
  loses the sparse model: its kept 20 % drift to 43.5 / 35.5.
- `init0` recovers only 16 % / 31 %: from zero, 100M tokens are far too few to rebuild 80 % of
  the weights. Starting from the pruned values is what makes the difference.

### Noise as the starting point (`initnoise`, 340M)

Gary asked whether starting the free slots from noise helps. It does not:

| Free slots start at | 50 %: ON | 80 %: ON |
|---|---|---|
| 0 (`init0`) | 19.657 / 20.640 | 33.301 / 28.322 |
| noise, 0.1 x the pruned values' RMS | 19.671 / 20.660 | 33.735 / 28.492 |
| noise, 1.0 x the pruned values' RMS | 22.646 / 22.836 | 79.257 / 48.564 |
| the pruned values (`initorig`) | **18.010 / 19.884** | **19.909 / 21.435** |

- Small noise behaves like zero (within 0.1 % at 50 %, 1 % at 80 %).
- Noise of the same size as the pruned values hurts: the first-step loss jumps (3.29 vs 3.10 at
  50 %, 7.61 at 80 %) and after 100M tokens the ON model is still worse than the sparse model it
  started from (22.6 vs 19.5; 79.3 vs 36.5).
- So `initorig` wins because of the information in the pruned values, not because of their
  magnitude. With the switch, every variant keeps OFF bit-identical to the EHWS model.

Not repeated on 1.3B, given how clear the 340M result is.

### Gated DeltaNet-1.3B (NRP RTX A6000, 2026-12-03)

Micro-batch 1 x accum 32 (same 65,536 tokens per step), about 5,600-6,200 tokens/s, 5 h per arm.

| Run | 50 %: ON | 50 %: OFF | 80 %: ON | 80 %: OFF |
|---|---|---|---|---|
| dense (original) | 10.307 / 13.759 | – | 10.307 / 13.759 | – |
| EHWS (sparse) | – | 12.312 / 14.920 | – | 22.033 / 22.252 |
| `init0` | 12.577 / 14.389 | = EHWS (bit-identical) | 20.554 / 19.387 | = EHWS (bit-identical) |
| `initorig` | **11.611** / 13.898 | = EHWS (bit-identical) | **12.509** / 14.683 | = EHWS (bit-identical) |
| `fullft` (control) | 11.647 / **13.697** | 12.725 / 14.694 | **12.402** / **14.508** | 25.954 / 24.487 |

- The 340M picture holds at 1.3B. At 80 %, `initorig` turns the EHWS model (22.0 / 22.3) into a
  12.5 / 14.7 model in the same tensor, closing 81 % (WikiText-2) and 89 % (C4) of the gap to the
  dense model; switching OFF gives the EHWS model bit for bit. `fullft` is only 0.9 % / 1.2 %
  better and destroys the sparse model (its kept 20 % drift to 26.0 / 24.5).
- At 50 %, `initorig` (11.61 / 13.90) closes 35 % of the WikiText-2 gap and 88 % of the C4 gap,
  slightly ahead of `fullft` on WikiText-2 (11.61 vs 11.65) and behind it on C4 (13.90 vs 13.70).
- `init0` again recovers little (13 % / 34 % at 80 %; at 50 % WikiText-2 gets slightly worse),
  and its loss stops falling after ~500 steps (at 90 %: 27 % / 40 %). See the learning-rate note
  below.

**90 % (only 10.01 % of each pruned linear kept; same count in every row)**

| Run | Switch ON | Switch OFF |
|---|---|---|
| dense (original) | 10.307 / 13.759 | – |
| EHWS 90 % (sparse) | – | 37.667 / 32.785 (document: 37.67 / 32.78) |
| `initorig` | **13.339 / 15.377** | = EHWS (bit-identical) |
| `init0` | 30.305 / 25.260 | = EHWS (bit-identical) |
| `fullft` (control) | **13.173 / 15.169** | 45.349 / 36.481 |

At 90 %, `initorig` hides a 13.3 / 15.4 model inside the 10 % EHWS model's tensor: 89 %
(WikiText-2) and 92 % (C4) of the gap to the dense model, with the OFF switch exact. That is
within 1.3 % / 1.4 % of `fullft`, whose kept 10 % drift to 45.3 / 36.5.

**Learning rate (80 %).** `init0` at lr 2e-4 instead of 5e-5 reaches 18.478 / 17.471 (from
20.554 / 19.387): 30 % / 56 % of the gap instead of 13 % / 34 %, still far behind `initorig`
(12.509 / 14.683). `initorig` also gains from the higher rate: 12.254 / 14.067 at lr 2e-4
(83 % / 96 % of the gap), now better than `fullft` at lr 5e-5 (12.402 / 14.508), with the OFF switch
still bit-identical to the EHWS model. lr 5e-5 was too low for this model; `fullft` was not rerun
at 2e-4, so the arms are compared at 5e-5 in the tables above.

Logs: `results/idea1-ehws-1202/nrp-13b50-init0-r1`, `nrp-13b80-fullft-r1` (single-arm Jobs) and
`nrp-a6k-w{2,3,4}-r1` (A6000 workers; one log per worker, tasks marked `=== TASK`).

