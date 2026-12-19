#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
source ./common_env.sh
bash "$HERE/scripts/verify.sh"
source "$HERE/scripts/ab_env.sh"
export PYTHONPATH="$SRC"
cd "$V3"
export SENSENOVA_FUSED_ROUTER_LINEAR=1
D="verification/$(date +%Y%m%d_%H%M%S_%N)"
mkdir -p "$D"
echo "$D" > latest_verify_dir.txt
hy-smi > "$D/hy-smi-before.txt" 2>&1 || true
set +e
python3 -u "$HERE/validation/verify_v3_router.py" --out "$D/results.json" 2>&1 | tee "$D/verify.log"
codes=("${PIPESTATUS[@]}")
set -e
printf 'verifier_rc=%s\ntee_rc=%s\n' "${codes[0]}" "${codes[1]}" > "$D/status.txt"
hy-smi > "$D/hy-smi-after.txt" 2>&1 || true
echo "VERIFY_DIR=$D"
[[ "${codes[0]}" == 0 && "${codes[1]}" == 0 ]]
