#!/bin/bash
# One-time setup on an Anvil LOGIN node (needs internet; installs only, no compute):
#   bash $LS_ROOT/code/anvil/setup_env.sh
# Creates $LS_ROOT/venv (Python 3.12 via uv), installs CUDA 12.8 PyTorch,
# transformers and flash-linear-attention, then downloads the model and data.
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$LS_ROOT" "$LS_WORK" "$LS_ROOT/logs"

if ! command -v uv >/dev/null 2>&1; then
    module load anaconda/2025.06-py313
    python -m pip install --user --quiet uv
    module unload anaconda/2025.06-py313
fi
uv --version

if [ ! -x "$LS_ROOT/venv/bin/python" ]; then
    uv venv --python 3.12 "$LS_ROOT/venv"
fi
source "$LS_ROOT/venv/bin/activate"
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch
uv pip install "transformers==5.24.1" huggingface_hub safetensors numpy pyarrow flash-linear-attention
python -c "import torch, transformers, fla; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'fla', getattr(fla, '__version__', '?'))"

# Model + raw data into $HF_HOME (compute jobs then run with HF_HUB_OFFLINE=1).
python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3.5-0.8B-Base', allow_patterns=['*.json','*.safetensors','*.txt','*.jinja']))"
python "$LS_CODE/scripts/idea1.py" --work "$LS_WORK" download --train-shards 2
du -sh "$HF_HOME" "$LS_ROOT/venv"
