#!/bin/bash
# Cheap pre-flight on an Anvil login node (no GPU work): the job environment
# activates under `set -euo pipefail`, and the model, tokenizer and every data
# file resolve from the local HF cache with HF_HUB_OFFLINE=1.
set -euo pipefail
source "$(dirname "$0")/env.sh"
export HF_HUB_OFFLINE=1
cd "$LS_CODE"
which python
python - <<'EOF' 2>&1 | grep -v -E "Triton is not supported|_cpu_device_warning"
import sys
sys.path.insert(0, ".")
import torch
from transformers import AutoConfig, AutoTokenizer

import lightswitch.evaluate, lightswitch.train, lightswitch.wanda  # noqa: F401
from lightswitch import data as D
from lightswitch.model import load_model, target_linears

mid = "Qwen/Qwen3.5-0.8B-Base"
print("tokenizer", len(AutoTokenizer.from_pretrained(mid)), "config", AutoConfig.from_pretrained(mid).model_type)
m = load_model(mid, dtype=torch.bfloat16)  # weights only, no forward pass
print("model", type(m).__name__, sum(p.numel() for p in m.parameters()), "params,", len(target_linears(m)), "target linears")
for f in [D.C4_CALIB_FILE, D.C4_VAL_FILE] + D.C4_TRAIN_FILES[:2]:
    print("data", D.fetch(D.C4_REPO, f))
print("data", D.fetch(D.WIKI_REPO, D.WIKI_TEST_FILE))
EOF
python scripts/idea1.py --help | head -2
echo ENV_OK
