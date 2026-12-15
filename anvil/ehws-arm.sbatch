#!/bin/bash
# Idea 1 on the EHWS Gated DeltaNet-1.3B 50% model: one arm on one A100 (gpu partition).
# Needs anvil/ehws-setup.sh to have run on the login node (work dir with data/ and mask.pt).
#   sbatch --export=ALL,ARM=init0    anvil/ehws-arm.sbatch   # also writes the dense / sparse baselines
#   sbatch --export=ALL,ARM=initorig anvil/ehws-arm.sbatch
#   sbatch --export=ALL,ARM=fullft   anvil/ehws-arm.sbatch
# Other sparsity: SP=80 (sparse model ...-EHWS-80pct, work dir work-ehws-gdn1.3b-80), e.g.
#   sbatch -J ls-ehws80 --export=ALL,ARM=init0,SP=80 anvil/ehws-arm.sbatch
# One pass over 100M C4 tokens: 1,525 steps x 65,536 tokens (micro-batch 1 x accum 32), lr 5e-5,
# the same recipe as the Qwen3.5 Wanda run. fp32 weights + grads + AdamW for 1.33B trainable
# linears are ~21 GB; if the first try runs out of memory it retries with activation checkpointing.
# Optional: STEPS=<n> caps the optimizer steps (0 = no training: evaluate the starting point).
# Ablation v2 (docs/ablation-v2.md): LR=<lr>, TAG=<suffix for the result name>, TRAIN_SEED=<n>,
# PARTIAL=1 (also evaluate attn-only / mlp-only / first-half / second-half switches), e.g.
#   ARM=fullft SP=80 LR=2e-4 TAG=_lr2e-4 PARTIAL=1 sbatch -J ls-v2 --export=ALL anvil/ehws-arm.sbatch
#SBATCH -A cis261249-gpu
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=10:00:00
#SBATCH -J ls-ehws
#SBATCH -o /anvil/scratch/x-fyang9/lightswitch/logs/%x-%j.out
set -euo pipefail
: "${ARM:?set ARM=init0|initorig|fullft}"
source /anvil/scratch/x-fyang9/lightswitch/code/anvil/env.sh
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$LS_CODE"
SP=${SP:-50}
W=${W:-$LS_ROOT/work-ehws-gdn1.3b-$SP}
SPARSE=${SPARSE:-ikimyaii/GatedDeltaNet-1.3B-semi-structured-EHWS-${SP}pct}
P="python -u scripts/idea1.py --work $W --model m-a-p/1.3B-100B-GatedDeltaNet-pure --sparse-model $SPARSE --eval-dtype fp16"
echo "arm=$ARM sparse=$SPARSE work=$W"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
test -f "$W/mask.pt" && test -f "$W/data/meta.json" || { echo "run anvil/ehws-setup.sh first" >&2; exit 2; }
if [ "$ARM" = init0 ]; then
  $P eval --mode dense
  $P eval --mode sparse
fi
EXTRA=()
if [ "${STEPS:-}" != 0 ]; then EXTRA+=(--save-weights); fi  # with 0 steps nothing was trained
if [ -n "${STEPS:-}" ]; then EXTRA+=(--max-steps "$STEPS"); fi
if [ -n "${LR:-}" ]; then EXTRA+=(--lr "$LR"); fi
if [ -n "${TAG:-}" ]; then EXTRA+=(--tag "$TAG"); fi
if [ -n "${TRAIN_SEED:-}" ]; then EXTRA+=(--train-seed "$TRAIN_SEED"); fi
if [ "${PARTIAL:-0}" = 1 ]; then EXTRA+=(--partial-evals); fi
echo "train args: ${EXTRA[*]}"
LOG="$LS_ROOT/logs/ehws$SP-train-$ARM${TAG:-}-$SLURM_JOB_ID.log"
if ! $P train --arm "$ARM" --micro-bs 1 --grad-accum 32 --log-every 10 "${EXTRA[@]}" 2>&1 | tee "$LOG"; then
  if grep -q "OutOfMemoryError" "$LOG"; then
    echo "=== OOM without activation checkpointing; retrying with --grad-ckpt ==="
    $P train --arm "$ARM" --micro-bs 1 --grad-accum 32 --log-every 10 --grad-ckpt "${EXTRA[@]}"
  else
    exit 1
  fi
fi
R="$W/results/$ARM${TAG:-}.json"
echo "=== FILE $R ==="; cat "$R"; echo
$P summary --metric ppl_elsa
echo ARM_OK
