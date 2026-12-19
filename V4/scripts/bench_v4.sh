#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/../benchmark/run_v4_profling.sh" bench v4
