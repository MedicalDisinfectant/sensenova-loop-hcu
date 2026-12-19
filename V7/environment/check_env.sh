#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
(cd "${DTK_ROOT:-/opt/dtk}" && sha256sum -c "$OLDPWD/config/verified_original_library.sha256")
python3 --version
