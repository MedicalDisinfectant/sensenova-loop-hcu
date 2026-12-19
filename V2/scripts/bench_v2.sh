#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common_env.sh"
bash "$HERE/scripts/wait_ready.sh"
export PYTHONPATH="$SRC" NO_PROXY=127.0.0.1 no_proxy=127.0.0.1
out=$(mktemp -d "$V2/bench_v2.XXXXXXXX")
echo "Results: $out"
cd "$SRC"
ARGS=(--backend sglang --host 127.0.0.1 --port 30000 --model "$MODEL" --tokenizer "$MODEL"
 --dataset-name random-ids --tokenize-prompt --random-input-len 128 --random-output-len 64
 --random-range-ratio 1 --num-prompts 1 --max-concurrency 1 --request-rate inf --warmup-requests 1
 --flush-cache --temperature 0 --seed 20261127 --output-details --disable-tqdm)
for i in 1 2 3; do
    python3 -u -m sglang.benchmark.serving "${ARGS[@]}" --output-file "$out/round_$i.jsonl" 2>&1 | tee "$out/round_$i.log"
done
