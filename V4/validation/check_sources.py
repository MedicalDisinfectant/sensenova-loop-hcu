#!/usr/bin/env python3
"""Verify the model files against the audited historical source fingerprints."""
import hashlib, importlib.util, json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent.parent
MANIFEST=json.loads((HERE/"source/source_manifest.json").read_text())
MODEL=Path("sglang/srt/models")
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()
def expected(version):
    v=version.lower()
    if v not in ("v3","v4"):raise ValueError(v)
    result={"sensenova_loop.py":MANIFEST[v+"_model_sha256"],
            "sensenova_mhc_triton.py":MANIFEST["sinkhorn_sha256"],
            "sensenova_mhc_bmm_triton.py":MANIFEST["bmm_sha256"]}
    result["sensenova_router_linear_triton.py"]=MANIFEST["router_sha256"]
    if v=="v4":result["sensenova_router_norm_triton.py"]=MANIFEST["norm_sha256"]
    return result
def check_tree(root,version,resolve_import=False):
    records=[]
    for name,h in expected(version).items():
        f=root/MODEL/name
        if not f.is_file() or sha(f)!=h:raise RuntimeError(f"STOP: source hash mismatch: {f}")
        if resolve_import:
            spec=importlib.util.find_spec("sglang.srt.models."+f.stem)
            if not spec or not spec.origin or Path(spec.origin).resolve()!=f.resolve():
                raise RuntimeError(f"STOP: unexpected module resolution: {f} {spec}")
        records.append(f"{h}  {f}")
    return records
if __name__=="__main__":
    version=sys.argv[1].lower()
    for r in check_tree(HERE.parent/version.upper()/"runtime/python",version,"--resolve" in sys.argv):
        print(r)
    print("SOURCE_VERIFIED",version.upper())
