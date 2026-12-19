#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
source ./common_env.sh
VERSION="${1:-}"
[[ "$VERSION" == v2 || "$VERSION" == v3 ]] || { echo "Usage: $0 {v2|v3}"; exit 2; }
python3 - "$VERSION" <<'PY'
import os,signal,sys
from pathlib import Path
v=sys.argv[1]
root=Path.cwd().resolve().parent
ptr=root/"runtime"/v/"latest_dir.txt"
if not ptr.is_file():raise SystemExit("No recorded A/B service")
d=Path(ptr.read_text().strip()).resolve()
if d.parent!=(root/"runtime"/v).resolve():raise SystemExit("STOP: invalid runtime directory")
pid=int((d/"server.pid").read_text())
if pid<=1:raise SystemExit("STOP: invalid PID")
proc=Path("/proc")/str(pid)
if not proc.exists():
    print("Recorded launcher is gone. Inspect GPU processes/port before next launch.")
    raise SystemExit(0)
cmd=(proc/"cmdline").read_bytes().split(b"\0")
env=(proc/"environ").read_bytes().split(b"\0")
src=(root if v=="v3" else Path(os.environ["V2_DIR"]).resolve())/"runtime/python"
if (b"sglang.launch_server" not in cmd or f"PYTHONPATH={src}".encode() not in env
    or f"SENSENOVA_AB_RUN_ID={d}".encode() not in env or os.getpgid(pid)!=pid):
    raise SystemExit("STOP: process ownership/group check failed; no signal sent")
os.killpg(pid,signal.SIGTERM)
print("Sent TERM to verified A/B process group",pid,"; confirm GPU/port idle before next launch.")
PY
