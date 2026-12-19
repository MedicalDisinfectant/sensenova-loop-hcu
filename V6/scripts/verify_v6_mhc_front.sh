#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
cd ..
source scripts/ab_env.sh
export PYTHONPATH="$PWD/runtime/python"
export SENSENOVA_FUSED_ROUTER_LINEAR=1
export SENSENOVA_V5_ROUTER_NORM=1
export SENSENOVA_V6_MHC_MERGE=1
export SENSENOVA_V7_MHC_FRONT=1
D="runtime/verification/$(date +%Y%m%d_%H%M%S_%N)"
mkdir -p "$D"
echo "$D" > runtime/latest_verify_dir.txt
hy-smi > "$D/hy-smi-before.txt" 2>&1 || true
set +e
python3 -u validation/verify_v6_mhc_front.py --out "$D/results.json" 2>&1 | tee "$D/verify.log"
codes=("${PIPESTATUS[@]}")
set -e
printf 'verifier_rc=%s\ntee_rc=%s\n' "${codes[0]}" "${codes[1]}" > "$D/status.txt"
hy-smi > "$D/hy-smi-after.txt" 2>&1 || true
echo "VERIFY_DIR=$D"
[[ "${codes[0]}" == 0 && "${codes[1]}" == 0 ]]
