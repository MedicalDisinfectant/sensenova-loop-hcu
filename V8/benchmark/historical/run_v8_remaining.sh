#!/usr/bin/env bash
set -euo pipefail

cd /root/private_data/sensenova-port/patches/V8

echo "========== V8 REMAINING BENCHMARK START =========="
date

for C in 1 2 4 8 16; do

    echo
    echo "========================================"
    echo "TEST: V8 512/512 C${C}"
    date
    echo "========================================"

    bash bench_v8_scaling.sh v8_text 512 512 "$C" 3

    echo "COMPLETED: V8 512/512 C${C}"
    date

done

echo "========== ALL V8 REMAINING BENCHMARKS PASS =========="
date
