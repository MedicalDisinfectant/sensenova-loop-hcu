#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common_env.sh"
(cd "$HERE/source" && sha256sum -c SHA256SUMS.txt)
BASE="$V0_DIR/source/python"
test -f "$BASE/sglang/launch_server.py"
(cd "$BASE" && echo "0e35fed31cb77c80b0d291f43fe0a6cf4510b986ccd21276f49000cf549f7793  sglang/srt/models/sensenova_loop.py" | sha256sum -c -)
mkdir -p "$V6"
if [[ -e "$SRC" || -L "$SRC" ]]; then
    echo "Already exists: $SRC. Run bash scripts/verify.sh to verify it."
    exit 1
fi
tmp="$(mktemp -d "$V6/.restore.XXXXXXXX")"
trap 'rm -rf -- "$tmp"' EXIT
cp -RL "$BASE" "$tmp/python"
for f in sensenova_loop.py sensenova_mhc_triton.py sensenova_mhc_bmm_triton.py sensenova_router_linear_triton.py sensenova_router_norm_triton.py sensenova_mhc_merge_fused_triton.py sensenova_mhc_front_fused_triton.py; do
    cp "$HERE/source/python/sglang/srt/models/$f" "$tmp/python/sglang/srt/models/$f"
done
mv -Tn "$tmp/python" "$SRC"
test ! -e "$tmp/python"
bash "$HERE/scripts/verify.sh"
