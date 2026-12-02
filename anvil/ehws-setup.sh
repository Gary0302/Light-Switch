#!/bin/bash
# Login node (has internet): download the EHWS / dense models and C4, then tokenize and
# build the mask once, so the GPU jobs (anvil/ehws-arm.sbatch) share one work dir offline.
#   bash anvil/ehws-setup.sh            # Gated DeltaNet-1.3B, EHWS 50%
set -euo pipefail
source /anvil/scratch/x-fyang9/lightswitch/code/anvil/env.sh
cd "$LS_CODE"
DENSE=${DENSE:-m-a-p/1.3B-100B-GatedDeltaNet-pure}
SPARSE=${SPARSE:-ikimyaii/GatedDeltaNet-1.3B-semi-structured-EHWS-50pct}
W=${W:-$LS_ROOT/work-ehws-gdn1.3b-50}
for repo in "$DENSE" "$SPARSE"; do
  python -u -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], allow_patterns=['*.json','*.safetensors','*.model']))" "$repo"
done
python -u scripts/idea1.py download --train-shards 3
export HF_HUB_OFFLINE=1
P="nice -n 10 python -u scripts/idea1.py --work $W --model $DENSE --sparse-model $SPARSE --eval-dtype fp16"
$P prepare --n-calib 0 --train-tokens 100000000 --c4-eval-windows 256 --c4-eval-docs 1100
$P mask
echo EHWS_SETUP_OK
