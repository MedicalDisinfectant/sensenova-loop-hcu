#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/start_ab.sh" v4
