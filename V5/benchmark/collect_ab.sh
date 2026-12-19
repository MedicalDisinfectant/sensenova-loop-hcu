#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
D="evidence/ab_$(date +%Y%m%d_%H%M%S_%N)"
mkdir -p "$D"
echo "$D" > latest_ab_evidence_dir.txt
failed=0
for section in benchmark regress config trace; do
    set +e
    python3 analyze_v5_evidence.py --section "$section" 2>&1 | tee "$D/${section}_ab.txt"
    codes=("${PIPESTATUS[@]}")
    set -e
    printf '%s analysis_rc=%s tee_rc=%s\n' "$section" "${codes[0]}" "${codes[1]}" >> "$D/status.txt"
    if [[ "${codes[0]}" != 0 || "${codes[1]}" != 0 ]]; then failed=1; fi
done
cat "$D/status.txt"
echo "AB_EVIDENCE_DIR=$D"
# Preserve partial/inconclusive outputs. A nonzero exit is deliberate.
exit "$failed"
