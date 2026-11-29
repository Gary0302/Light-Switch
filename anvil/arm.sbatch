#!/bin/bash
# One production arm on one A100 (gpu partition). Needs the smoke job's outputs
# (work/data, work/mask.pt). Submit with:
#   sbatch --export=ALL,ARM=init0    anvil/arm.sbatch
#   sbatch --export=ALL,ARM=initorig anvil/arm.sbatch
#   sbatch --export=ALL,ARM=fullft   anvil/arm.sbatch
# Optional: STEPS=<n> caps the optimizer steps (default: one pass over work/data/train.npy).
#SBATCH -A cis261249-gpu
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH -J ls-arm
#SBATCH -o /anvil/scratch/x-fyang9/lightswitch/logs/%x-%j.out
set -euo pipefail
: "${ARM:?set ARM=init0|initorig|fullft}"
source /anvil/scratch/x-fyang9/lightswitch/code/anvil/env.sh
export HF_HUB_OFFLINE=1
cd "$LS_CODE"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
EXTRA=()
if [ -n "${STEPS:-}" ]; then EXTRA+=(--max-steps "$STEPS"); fi
python scripts/idea1.py --work "$LS_WORK" train --arm "$ARM" --micro-bs 2 --grad-accum 16 --save-weights "${EXTRA[@]}"
python scripts/idea1.py --work "$LS_WORK" summary
echo ARM_OK
