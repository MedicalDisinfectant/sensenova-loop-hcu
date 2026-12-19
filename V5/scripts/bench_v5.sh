#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/../benchmark/run_v5_profling.sh" bench v5
