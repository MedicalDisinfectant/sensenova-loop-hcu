#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
source ./common_env.sh
mkdir -p "$V3/evidence"
cd "$V3/evidence"
MODE="${1:-}"; VERSION="${2:-v3}"
[[ "$VERSION" == v2 || "$VERSION" == v3 ]] || { echo "version must be v2 or v3"; exit 2; }
case "$MODE" in bench) KIND=benchmarks;; profile) KIND=profiles;; regress) KIND=regressions;; *) echo "Usage: $0 {bench|profile|regress} [v2|v3]"; exit 2;; esac
# Same benchmark client tree for both services (model source is independent).
bash "$HERE/scripts/wait_ready.sh" "$VERSION"
bash "$HERE/scripts/verify.sh"
export PYTHONPATH="$SRC"
D="$PWD/$KIND/${VERSION}_graph_on_$(date +%Y%m%d_%H%M%S_%N)"
mkdir -p "$D"
echo "${D#"$PWD"/}" > "latest_${VERSION}_${MODE}_dir.txt"
printf 'version=%s\nmode=%s\nstatus=STARTED\n' "$VERSION" "$MODE" > "$D/status.txt"
SERVER=""
finish() {
    rc=$?
    set +e
    [[ -z "$SERVER" || ! -f "$SERVER" ]] || cp "$SERVER" "$D/server.log"
    hy-smi > "$D/hy-smi-after.txt" 2>&1
    curl -fsS --max-time 8 http://127.0.0.1:30000/health > "$D/health_after.txt" 2>&1
    health_rc=$?
    echo "health_after_rc=$health_rc" >> "$D/status.txt"
    if [[ "$rc" == 0 && "$health_rc" != 0 ]]; then rc=1; fi
    printf 'exit_code=%s\n' "$rc" >> "$D/status.txt"
    if [[ "$rc" == 0 ]]; then echo "status=SUCCESS" >> "$D/status.txt"; else echo "status=FAILED_OR_PARTIAL" >> "$D/status.txt"; fi
    find "$D" -type f -printf '%p  %s bytes\n' > "$D/file_list.txt"
    echo "RESULT_DIR=$D"; cat "$D/status.txt"
    trap - EXIT
    exit "$rc"
}
trap finish EXIT
curl -fsS --max-time 20 http://127.0.0.1:30000/health > "$D/health.txt"
python3 "$HERE/benchmark/capture_server.py" "$VERSION" "$D" | tee "$D/config_check.txt"
SERVER="$(cat "$D/runtime_dir.txt")/server.log"
hy-smi > "$D/hy-smi-before.txt" 2>&1 || true
MODEL="$MODEL_PATH"
ARGS=(--backend sglang --host 127.0.0.1 --port 30000 --model "$MODEL" --tokenizer "$MODEL"
 --dataset-name random-ids --tokenize-prompt --random-input-len 128 --random-output-len 64
 --random-range-ratio 1 --num-prompts 1 --max-concurrency 1 --request-rate inf --warmup-requests 1
 --flush-cache --temperature 0 --seed 20261127 --output-details --disable-tqdm)
if [[ "$MODE" == regress ]]; then
    python3 -u "$HERE/benchmark/fixed_input.py" "$D" 2>&1 | tee "$D/regress.log"
elif [[ "$MODE" == bench ]]; then
    for i in 1 2 3; do
        python3 -u -m sglang.benchmark.serving "${ARGS[@]}" --output-file "$D/round_$i.jsonl" 2>&1 | tee "$D/round_$i.log"
    done
    python3 "$HERE/benchmark/analyze_v3_evidence.py" --section benchmark --single-bench "$D" | tee "$D/summary.txt"
else
    # Preserve both the client failure code and any complete raw traces.
    set +e
    python3 -u -m sglang.benchmark.serving "${ARGS[@]}" \
        --profile --profile-activities CPU GPU --profile-by-stage --profile-num-steps 10 \
        --profile-output-dir "$D" --output-file "$D/benchmark_result.jsonl" 2>&1 | tee "$D/profile_client.log"
    codes=("${PIPESTATUS[@]}"); client_rc="${codes[0]}"; tee_rc="${codes[1]}"
    set -e
    echo "profile_client_rc=$client_rc" >> "$D/status.txt"
    echo "profile_log_tee_rc=$tee_rc" >> "$D/status.txt"
    [[ ! -f "$SERVER" ]] || cp "$SERVER" "$D/server_fault.log"
    # gzip CRC and JSON parse occur in analyzer; offline analysis even after VMFault.
    set +e
    python3 "$HERE/benchmark/analyze_v3_evidence.py" --section trace --single-profile "$D" --expected-version "$VERSION" 2>&1 | tee "$D/trace_summary.txt"
    acodes=("${PIPESTATUS[@]}"); analysis_rc="${acodes[0]}"; analysis_tee_rc="${acodes[1]}"
    set -e
    echo "analysis_rc=$analysis_rc" >> "$D/status.txt"
    result_rc=0
    python3 - "$D/benchmark_result.jsonl" <<'PY' || result_rc=$?
import json,sys
r=json.loads(open(sys.argv[1]).read().splitlines()[-1])
assert r["completed"]==1 and r["input_lens"]==[128] and r["output_lens"]==[64],r
print("PROFILE_REQUEST_COMPLETED")
PY
    echo "profile_result_rc=$result_rc" >> "$D/status.txt"
    [[ "$result_rc" == 0 && "$client_rc" == 0 && "$tee_rc" == 0 && "$analysis_rc" == 0 && "$analysis_tee_rc" == 0 ]] || exit 1
fi
