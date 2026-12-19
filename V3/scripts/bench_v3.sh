#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/run_v3_profling.sh" bench v3
