# Source this on Anvil (login node or inside a job) to get the Light-Switch environment.
export LS_ROOT="${LS_ROOT:-/anvil/scratch/$USER/lightswitch}"
export LS_CODE="$LS_ROOT/code"
export LS_WORK="${LS_WORK:-$LS_ROOT/work}"
export HF_HOME="$LS_ROOT/hf_home"
export UV_CACHE_DIR="$LS_ROOT/uv_cache"
export UV_PYTHON_INSTALL_DIR="$LS_ROOT/uv_python"
export TRITON_CACHE_DIR="$LS_ROOT/triton_cache"
export TOKENIZERS_PARALLELISM=true
export PYTHONUNBUFFERED=1
export PATH="$HOME/.local/bin:$PATH"
if [ -f "$LS_ROOT/venv/bin/activate" ]; then
    source "$LS_ROOT/venv/bin/activate"
fi
