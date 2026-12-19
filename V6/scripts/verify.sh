#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common_env.sh"
(cd "$HERE/source" && sha256sum -c SHA256SUMS.txt)
test -s "$SRC/sglang/launch_server.py"
for f in sensenova_loop.py sensenova_mhc_triton.py sensenova_mhc_bmm_triton.py sensenova_router_linear_triton.py sensenova_router_norm_triton.py sensenova_mhc_merge_fused_triton.py sensenova_mhc_front_fused_triton.py; do
    cmp "$HERE/source/python/sglang/srt/models/$f" "$SRC/sglang/srt/models/$f"
done
echo "PASS V6 overlay"
