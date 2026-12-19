#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
exec bash start_ab.sh v2
