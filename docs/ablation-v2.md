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

Phase A runs on Anvil (A100 40 GB, `gpu` partition; the two zero-training baselines on `gpu-debug`),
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

## Results

(pending)
