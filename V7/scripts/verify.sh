#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
(cd source && sha256sum -c SHA256SUMS.txt)
if [[ -n "${TUNED_LIBRARY_DIR:-}" ]]; then
  manifest="$PWD/config/verified_tuned_library.sha256"
  (cd "$TUNED_LIBRARY_DIR" && sha256sum -c "$manifest")
fi
