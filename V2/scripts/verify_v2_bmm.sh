#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common_env.sh"
bash "$HERE/scripts/verify.sh"
export PYTHONPATH="$SRC" HIP_VISIBLE_DEVICES=0
unset PYTHONOPTIMIZE
mkdir -p "$V2/verification"
out=$(mktemp -d "$V2/verification/run.XXXXXXXX")
echo "Results: $out"
python3 -u "$HERE/validation/verify_v2_bmm.py" --out "$out/results.json" 2>&1 | tee "$out/verify.log"
