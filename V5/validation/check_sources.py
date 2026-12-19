#!/usr/bin/env python3
"""Check actual local sources against audited historical bytes."""
import hashlib, importlib.util, json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent.parent
MODEL=Path("sglang/srt/models")
MANIFEST=json.loads((HERE/"source/source_manifest.json").read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()
def check_tree(root,version,resolve_import=False):
    root=Path(root).resolve()
    records=[]
    for name,h in MANIFEST["versions"][version.lower()].items():
        f=root/MODEL/name
        if not f.is_file() or sha(f)!=h:
            raise RuntimeError(f"STOP: source hash mismatch or missing: {f}")
        if resolve_import:
            spec=importlib.util.find_spec("sglang.srt.models."+f.stem)
            if not spec or not spec.origin or Path(spec.origin).resolve()!=f.resolve():
                raise RuntimeError(f"STOP: wrong import resolution: {f} {spec}")
        records.append(f"{h}  {f}")
    return records
if __name__=="__main__":
    v=sys.argv[1].lower()
    for r in check_tree(HERE.parent/v.upper()/"runtime/python",v,"--resolve" in sys.argv):print(r)
    print("SOURCE_VERIFIED",v.upper())
