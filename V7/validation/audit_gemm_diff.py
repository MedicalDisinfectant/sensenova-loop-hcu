#!/usr/bin/env python3
"""Reconstruct the actual deterministic BF16 inputs; inspect every differing
output coordinate against a CPU FP64 dot product. Diagnostic, not a new tolerance."""
import csv, hashlib, json, sys
from pathlib import Path
import torch
root=Path(sys.argv[1])
out=root/"difference_audit"
out.mkdir(exist_ok=True)
torch.set_num_threads(2)
torch.cuda.set_device(0)

def digest(t):
    h=hashlib.sha256()
    for chunk in t.split(1024,dim=0):
        h.update(chunk.detach().cpu().contiguous().view(torch.int16).numpy().tobytes())
    return h.hexdigest()

def order(t):
    bits=t.contiguous().view(torch.int16).to(torch.int32)&65535
    mag=bits&32767
    return torch.where((bits&32768)!=0,32768-mag,32768+mag)

old=torch.load(root/"old/outputs.pt",map_location="cpu",weights_only=True)
new=torch.load(root/"new/outputs.pt",map_location="cpu",weights_only=True)
a={r["key"]:r for r in json.loads((root/"old/results.json").read_text())}
b={r["key"]:r for r in json.loads((root/"new/results.json").read_text())}
assert len(old)==33 and set(old)==set(new)==set(a)==set(b)
summary=[]; details=[]; total=0
with torch.no_grad():
    for key in sorted(old):
        u,v=old[key],new[key]
        assert u.dtype==v.dtype==torch.bfloat16 and u.shape==v.shape
        assert torch.isfinite(u).all() and torch.isfinite(v).all()
        assert a[key]["input_sha256"]==b[key]["input_sha256"]
        assert a[key]["weight_sha256"]==b[key]["weight_sha256"]
        coords=(u!=v).nonzero()
        if not len(coords):continue
        m,n,k=[int(x) for x in key.split("_")]
        g=torch.Generator(device="cuda")
        g.manual_seed(20261127+m+k)
        w=torch.randn((m,k),dtype=torch.bfloat16,device="cuda",generator=g)
        g.manual_seed(20261127+m+n+k)
        x=torch.randn((n,k),dtype=torch.bfloat16,device="cuda",generator=g)
        assert digest(w)==a[key]["weight_sha256"],(key,"weight digest mismatch")
        assert digest(x)==a[key]["input_sha256"],(key,"input digest mismatch")
        refs=[]
        for block in coords.split(64):
            xx=x[block[:,0].to(x.device)].cpu().double()
            ww=w[block[:,1].to(w.device)].cpu().double()
            refs.append((xx*ww).sum(dim=1))
        ref=torch.cat(refs)
        rr,cc=coords.unbind(1)
        av,bv=u[rr,cc],v[rr,cc]
        rounded=ref.to(torch.bfloat16)
        ea=(av.double()-ref).abs()
        eb=(bv.double()-ref).abs()
        ulp_ab=(order(av)-order(bv)).abs()
        ulp_a=(order(av)-order(rounded)).abs()
        ulp_b=(order(bv)-order(rounded)).abs()
        for i in range(len(coords)):
            details.append(dict(key=key,row=int(rr[i]),column=int(cc[i]),
                old=float(av[i]),new=float(bv[i]),ref_fp64=float(ref[i]),
                ref_rounded_bf16=float(rounded[i]),old_abs_error=float(ea[i]),
                new_abs_error=float(eb[i]),ab_ulp=int(ulp_ab[i]),
                old_ref_ulp=int(ulp_a[i]),new_ref_ulp=int(ulp_b[i])))
        row=dict(key=key,different=int(len(coords)),old_matches_rounded_ref=int((av==rounded).sum()),
                 new_matches_rounded_ref=int((bv==rounded).sum()),
                 neither_matches_rounded_ref=int(((av!=rounded)&(bv!=rounded)).sum()),
                 max_ab_ulp=int(ulp_ab.max()),max_old_ref_ulp=int(ulp_a.max()),max_new_ref_ulp=int(ulp_b.max()),
                 max_old_abs_error=float(ea.max()),max_new_abs_error=float(eb.max()))
        summary.append(row)
        total+=len(coords)
        print(json.dumps(row),flush=True)
        del w,x
assert len(summary)==7 and total==640,(len(summary),total)
with (out/"different_elements.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(details[0]))
    writer.writeheader();writer.writerows(details)
report={"nonexact_shapes":len(summary),"different_elements":total,
        "max_ab_ulp":max(r["max_ab_ulp"] for r in summary),
        "old_matches_rounded_ref":sum(r["old_matches_rounded_ref"] for r in summary),
        "new_matches_rounded_ref":sum(r["new_matches_rounded_ref"] for r in summary),
        "neither_matches_rounded_ref":sum(r["neither_matches_rounded_ref"] for r in summary),
        "cases":summary,
        "note":"Reference is a CPU FP64 dot product rounded using PyTorch BF16 conversion, only at changed output coordinates. No unapproved numerical acceptance tolerance."}
(out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
print("FP64_CHANGED_COORDINATE_AUDIT_COMPLETE",total)
