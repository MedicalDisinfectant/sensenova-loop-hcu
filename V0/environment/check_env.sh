#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
for name in system dtkenv gpu python-packages-check model-file-check touch-gpu-check; do
    bash "$HERE/$name.sh"
done
