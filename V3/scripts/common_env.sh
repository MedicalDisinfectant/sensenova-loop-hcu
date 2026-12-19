#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
V3="$HERE/runtime"
SRC="$V3/python"
V0_DIR="${V0_DIR:-$HERE/../V0}"
export V2_DIR="${V2_DIR:-$HERE/../V2}"
export MODEL_PATH="${MODEL_PATH:-/SenseNova-Loop-9B}"
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1
unset PYTHONOPTIMIZE
