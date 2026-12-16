# Idea 1, ablation v2 (80 % and 90 % only)

Started 2026-12-16. Gary asked to "continue on the next version of the ablation experiments". This
round follows the advisor's reply to the 12-08 update: 50 % sparsity is probably not useful, so only 80 %+,
and the paper needs experiments that prove the message (the on/off switch) and experiments that
explain it. Gary did not answer the scope question (fair comparison + seeds / other pruning methods /
partial switching / downstream tasks), so this round runs the first block, which the others build on,
and adds the cheap partial-switch evals to every run so that block needs no retraining later.

Model: Gated DeltaNet-1.3B (`m-a-p/1.3B-100B-GatedDeltaNet-pure`), EHWS 80 % and 90 %
(`ikimyaii/GatedDeltaNet-1.3B-semi-structured-EHWS-{80,90}pct`). Data, recipe and evaluation are
those of `docs/idea1-ehws.md` (100M C4 tokens, ELSA-protocol perplexity), except as listed.

## What v1 left open

1. **Unfair learning rates.** lr 5e-5 was too low: at 80 %, `initorig` at 2e-4 beat `fullft` at 5e-5,
   but `fullft` was never run at 2e-4, and 90 % ran only at 5e-5.
2. **One seed.** Differences of a few percent are not established.
3. **No zero-training baseline.** How much of `initorig`'s ON model comes from copying the pruned
   values back, and how much from training? (EHWS refit the kept weights, so `initorig` at step 0
   is not the dense model.)
4. **Which parts matter?** With every run switched ON as a whole, nothing says whether the recovered
   ability sits in the attention or MLP linears, or in early or late layers (the README's per-layer
   router question).

## Runs

Phase A (this submission): learning-rate check at 80 %, all arms at 2e-4 at 90 %, zero-training
baselines. Every run also evaluates partial switches (`--partial-evals`): ON in only the attention
linears (q, k, v, a, b, g, o), only the MLP (gate, up, down), only layers 0-11, only layers 12-23.

| Task | Sparsity | Arm | lr | Why |
|---|---|---|---|---|
| `13b80-initorig-step0` | 80 % | `initorig`, 0 steps | - | open point 3 |
| `13b90-initorig-step0` | 90 % | `initorig`, 0 steps | - | open point 3 |
| `13b80-fullft-lr2e-4` | 80 % | `fullft` | 2e-4 | open point 1 |
| `13b80-initorig-lr4e-4` | 80 % | `initorig` | 4e-4 | is 2e-4 still too low? |
| `13b80-fullft-lr4e-4` | 80 % | `fullft` | 4e-4 | same |
| `13b80-init0-lr4e-4` | 80 % | `init0` | 4e-4 | same |
| `13b90-initorig-lr2e-4` | 90 % | `initorig` | 2e-4 | open point 1 |
| `13b90-fullft-lr2e-4` | 90 % | `fullft` | 2e-4 | open point 1 |
| `13b90-init0-lr2e-4` | 90 % | `init0` | 2e-4 | open point 1 |

Phase B: seeds 1 and 2 (`--train-seed`, which changes the data order) for `initorig` and `fullft` at
80 % and 90 %. Gary asked on 12-16 to line up NRP as well, so instead of waiting for phase A to pick
the learning rate, NRP runs these eight at lr 2e-4 now (`nrp/queue-ablation-v2.txt`, workers `s1`-`s4`):
with phase A's seed 0 that gives a three-seed table at 2e-4 either way. If 4e-4 wins at 80 %, its
seeds follow.

Not in this round (waiting for Gary): the same switch on the ELSA / Wanda / SparseGPT checkpoints
at huggingface.co/ikimyaii, and zero-shot downstream tasks (lm-eval).

## Execution

In the end, everything except the two zero-training baselines ran on NRP (see the dedupe log in
`nrp/queue-ablation-v2.txt`): Anvil had not started any trained job after 27 h. The original plan:
phase A runs on Anvil (A100 40 GB, `gpu` partition; the two zero-training baselines on `gpu-debug`),
submitted 2026-12-16 as Slurm jobs 22768890-22768914 with `anvil/ehws-arm.sbatch`
(`ARM=... SP=80|90 LR=... TAG=... PARTIAL=1`, `STEPS=0` for the baselines). Each trained run also
keeps its ON linears (`--save-weights`, fp32) in the Anvil work dir, so downstream evals can reuse them
without retraining. The work dirs share one tokenized data dir; the masks match v1's exactly
(sha256 `558a8e99...` at 80 %, `5cceb6f6...` at 90 %), and each `init0` job re-evaluates the dense and
EHWS models as a check that Anvil reproduces v1's numbers.

Why not NRP: on 2026-12-16 every 48 GB card there (`nvidia.com/rtxa6000`, L40, L40S) was taken. The
A6000s and A40s offered under `nvidia.com/pgpu` schedule, but a container on them sees no CUDA
device (two workers failed at the CUDA check), so that resource is not usable for Jobs.
Phase B runs on NRP through `nrp/ablation-v2-worker-job.yaml` (A6000 via `nvidia.com/rtxa6000` for
`s1`/`s2`, L40 / L40S via `nvidia.com/gpu` for `s3`/`s4`); both pools were full on 12-16, so the
workers wait in Pending until a card frees up.

## Results (phases A and B done, 2026-12-16)

ELSA-protocol perplexity, WikiText-2 / C4, lower is better. Dense model 10.307 / 13.759; EHWS 80 %
22.033 / 22.252; EHWS 90 % 37.667 / 32.785 (both re-measured here, identical to v1). 100M C4 tokens,
1,525 steps. "Gap closed" = share of the distance from switch OFF (EHWS) to dense that switch ON recovers.

### 1. Fair comparison, three seeds at lr 2e-4

| Sparsity | Arm | Switch ON, mean ± sd (3 seeds) | Gap closed | Switch OFF |
|---|---|---|---|---|
| 80 % | `initorig` | **12.170 ± 0.074 / 14.052 ± 0.013** | 84 % / 97 % | = EHWS, bit for bit |
| 80 % | `fullft` (no switch) | 12.175 ± 0.084 / 13.927 ± 0.012 | 84 % / 98 % | 29.495 / 26.629 (destroyed) |
| 90 % | `initorig` | **12.734 ± 0.120 / 14.346 ± 0.015** | 91 % / 97 % | = EHWS, bit for bit |
| 90 % | `fullft` (no switch) | 12.664 ± 0.094 / 14.220 ± 0.015 | 91 % / 98 % | 57.196 / 43.644 (destroyed) |

Seeds (WikiText-2 / C4). 80 % `initorig`: 12.254 / 14.067 (seed 0, from v1), 12.144 / 14.041,
12.114 / 14.048. 80 % `fullft`: 12.237 / 13.940, 12.209 / 13.916, 12.080 / 13.923. 90 % `initorig`:
12.710 / 14.362, 12.864 / 14.335, 12.627 / 14.339. 90 % `fullft`: 12.687 / 14.237, 12.745 / 14.214,
12.561 / 14.209. The seed changes only the data order.

- Once both arms get the same learning rate, keeping the switch costs nothing measurable on
  WikiText-2 (the means differ by less than one seed sd) and about 0.9 % on C4 (0.13 PPL, ten times
  the seed sd, so real but small). In exchange the OFF model is the EHWS model exactly, while
  unconstrained training ruins its sparse part (80 %: 22.0 -> 29.5; 90 %: 37.7 -> 57.2).
- At 90 % sparsity the hidden model recovers 91 % / 97 % of the gap, more than at 80 %, because the
  90 % EHWS model starts much further away.

### 2. Learning rate (80 %, seed 0)

| Arm | lr 5e-5 (v1) | lr 2e-4 | lr 4e-4 |
|---|---|---|---|
| `initorig` | 12.509 / 14.683 | 12.254 / 14.067 | 12.483 / 13.941 |
| `fullft` | 12.402 / 14.508 | 12.237 / 13.940 | 12.522 / 13.904 |
| `init0` | 20.554 / 19.387 | 18.478 / 17.471 | 17.868 / 16.765 |

lr 4e-4 trades WikiText-2 for C4 (the training distribution) for both `initorig` and `fullft`, so 2e-4
stays the reference. `init0` keeps improving with the learning rate but still recovers only 36 % / 65 %
of the gap at 80 % (lr 4e-4) and 45 % / 62 % at 90 % (lr 2e-4: 25.238 / 21.022): starting from zero is
far behind at every learning rate tried.

### 3. Zero-training baseline: the pruned values alone do not help

| Sparsity | Switch OFF (EHWS) | ON, pruned values put back, no training | ON after training (`initorig`, mean) |
|---|---|---|---|
| 80 % | 22.033 / 22.252 | 24.160 / 30.547 | 12.170 / 14.052 |
| 90 % | 37.667 / 32.785 | 351.8 / 505.9 | 12.734 / 14.346 |

Putting the pruned values back without training makes the model worse than the sparse one, badly so at
90 %: EHWS refit the kept weights to work alone, and the old values no longer fit them. So the ON model's
quality comes from training, and the pruned values matter as a starting point (`init0` and noise starts
train to far worse models, section 2 and v1).

### 4. Partial switches: by depth partly, by block type not at all

Switch ON in one subset of the pruned linears, the rest OFF (mean over seeds at lr 2e-4; `initorig`
80 % has 2 seeds, the rest 3):

| Switched ON | 80 % `initorig` | 90 % `initorig` | 80 % untrained | 90 % untrained |
|---|---|---|---|---|
| nothing (= EHWS) | 22.03 / 22.25 | 37.67 / 32.79 | 22.03 / 22.25 | 37.67 / 32.79 |
| layers 0-11 | 21.12 / 21.04 | 62.18 / 47.81 | 27.41 / 28.46 | 927.0 / 858.9 |
| layers 12-23 | **17.29 / 18.67** | 65.10 / 62.45 | 29.63 / 32.12 | 205.7 / 195.2 |
| attention linears only | 66.23 / 57.86 | 6,080 / 5,733 | 98.37 / 90.52 | 10,906 / 9,009 |
| MLP linears only | 48.61 / 33.63 | 366.4 / 168.1 | 50.09 / 39.83 | 438.6 / 312.8 |
| everything | 12.17 / 14.05 | 12.73 / 14.35 | 24.16 / 30.55 | 351.8 / 505.9 |

- At 80 %, switching on only the second half of the layers recovers about 48 % / 43 % of what the full
  switch recovers; the first half gives 9 % / 15 %. At 90 % every partial switch is worse than OFF.
- Switching on only the attention or only the MLP linears breaks the model at both sparsities, already
  before training.
- So the trained free slots work as one block: a router that switches parts of the network
  (per layer, or attention vs MLP) would need training that samples those partial switches; training
  with everything ON does not give usable partial models, except roughly by depth at 80 %.

### Logs

`results/ablation-v2-1216/nrp/lightswitch-v2-s{1,2,3,4}-1216-r*.log` (each result JSON between
`=== FILE` markers; NRP A6000 for s1 / s2, L40 for s3 / s4) and `results/ablation-v2-1216/anvil/`
(the two zero-training baselines, A100). Dedupe history between the clusters: `nrp/queue-ablation-v2.txt`.
