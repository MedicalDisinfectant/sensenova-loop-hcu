"""Release checks for the restored V2 and V3 model modules."""
import hashlib, json, os, sys
from pathlib import Path
from importlib.util import find_spec

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "runtime"
MODEL = Path("sglang/srt/models")
MANIFEST = json.loads((ROOT/"source/source_manifest.json").read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def check_tree(src, version, resolve=False):
    if version not in ("v2", "v3"):
        raise SystemExit("Expected v2 or v3")
    modules = {"sensenova_loop": version+"_model_sha256",
               "sensenova_mhc_triton": "sinkhorn_sha256",
               "sensenova_mhc_bmm_triton": "bmm_sha256"}
    if version == "v3":
        modules["sensenova_router_linear_triton"] = "router_sha256"
    if not (src/"sglang/launch_server.py").is_file():
        raise SystemExit("Restore "+version+" first: "+str(src))
    for name,key in modules.items():
        target = src/MODEL/(name+".py")
        if not target.is_file() or target.is_symlink() or sha(target)!=MANIFEST[key]:
            raise SystemExit("Module missing or modified: "+str(target))
        if resolve:
            spec = find_spec("sglang.srt.models."+name)
            if not spec or not spec.origin or Path(spec.origin).resolve()!=target.resolve():
                raise SystemExit("Unexpected module resolution: "+name)
    print("SOURCE_VERIFIED", version, len(modules), src)

if __name__=="__main__":
    check_tree(Path(os.environ["PYTHONPATH"]), sys.argv[1], "--resolve" in sys.argv)
