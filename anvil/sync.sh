#!/bin/bash
# Run on the Mac: copy the code (not venv / work artifacts) to Anvil scratch.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${LS_ROOT_REMOTE:-/anvil/scratch/x-fyang9/lightswitch}/code/"
ssh anvil "mkdir -p '$DEST'"
rsync -az --delete --exclude .venv --exclude work --exclude __pycache__ --exclude .git \
    --exclude '*.pdf' "$HERE/" "anvil:$DEST"
echo "synced to anvil:$DEST"
