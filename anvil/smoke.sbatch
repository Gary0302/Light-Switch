#!/bin/bash
# Pipeline check on one A100 in gpu-debug (30 min cap). Runs every stage for real
# except training, which is cut to a few steps per arm:
#   prepare (real data) -> Wanda 2:4 mask (real calibration) -> dense + sparse PPL (full)
#   -> each arm: 8 steps at the production micro-batch, switch check, short eval.
# Finished stages are skipped on a rerun, so a timeout loses only the stage in flight.
#SBATCH -A cis261249-gpu
#SBATCH -p gpu-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH -J ls-smoke
#SBATCH -o /anvil/scratch/x-fyang9/lightswitch/logs/%x-%j.out
set -euo pipefail
source /anvil/scratch/x-fyang9/lightswitch/code/anvil/env.sh
export HF_HUB_OFFLINE=1
cd "$LS_CODE"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda ok', torch.cuda.is_available())"

P="python scripts/idea1.py --work $LS_WORK"
$P prepare --n-calib 128 --train-tokens 100000000 --c4-eval-windows 256
$P mask --calib-batch 8
$P eval --mode dense
$P eval --mode sparse
for arm in init0 initorig fullft; do
    $P --eval-max-windows 16 train --arm "$arm" --tag _smoke --max-steps 8 --micro-bs 2 --grad-accum 4 --log-every 1
done
$P summary
echo SMOKE_OK
