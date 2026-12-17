#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

echo "========== V0 BENCHMARK START =========="
date

for L in 128 512; do
    for C in 1 2 4 8 16; do

        echo
        echo "========================================"
        echo "TEST: V0 ${L}/${L} C${C}"
        date
        echo "========================================"

        bash "$HERE/bench_v0_scaling.sh" "$L" "$L" "$C" 3

        echo "COMPLETED: V0 ${L}/${L} C${C}"
        date

    done
done

echo "========== ALL V0 BENCHMARKS PASS =========="
date
