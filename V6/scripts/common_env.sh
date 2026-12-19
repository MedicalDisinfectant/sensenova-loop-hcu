#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
V6="$HERE/runtime"
SRC="$V6/python"
MODEL="${MODEL_PATH:-/SenseNova-Loop-9B}"
V0_DIR="${V0_DIR:-$HERE/../V0}"
