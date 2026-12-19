#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/stop_ab.sh" v7
