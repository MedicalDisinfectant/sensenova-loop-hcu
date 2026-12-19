#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../scripts/common_env.sh"
echo "Using V0 environment checks"
cd "$V0_DIR"
bash environment/check_env.sh
