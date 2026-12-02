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
| `fullft` (control) | as `initorig` | every position of the same linears, so there is no switch |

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

Pending: 340M arms on NRP 3090s (`lightswitch-ehws340m-<arm>-1202-r1`), 1.3B arms on Anvil
(jobs 22528558 / 22528559 / 22528560).
