#!/usr/bin/env python3
"""Installed V5 Merge verification (strict equality, no tolerance override)."""
import argparse,json,os,socket,time,sys,hashlib
from pathlib import Path
from check_sources import HERE,MODEL,check_tree
ap=argparse.ArgumentParser()
ap.add_argument("--out",type=Path,required=True)
args=ap.parse_args()
out=args.out
if out.exists():raise SystemExit("STOP: results file exists")
out.parent.mkdir(parents=True,exist_ok=True)
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    s.bind(("127.0.0.1",30000))
assert os.environ.get("SENSENOVA_V6_MHC_MERGE")=="1"
assert os.environ.get("SENSENOVA_FUSED_BMM")=="1"
assert os.environ.get("SENSENOVA_V6_MHC_MERGE_DEBUG")=="0"
for v in ("v4","v5"):
    for line in check_tree(HERE.parent/v.upper()/"python",v,v=="v5"):print(line,flush=True)
import torch,triton
from sglang.srt.models import sensenova_mhc_merge_fused_triton as merge
from sglang.srt.models.sensenova_mhc_bmm_triton import mhc_bmm_2stream
assert torch.cuda.is_available()
assert Path(merge.__file__).resolve()==HERE/"python"/MODEL/"sensenova_mhc_merge_fused_triton.py"
torch.manual_seed(20261202)
torch.cuda.manual_seed_all(20261202)
data=dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),triton=str(triton.__version__),
          seed=20261202,completed=False,passed=False,cases=[],source_hashes={v:check_tree(HERE.parent/v.upper()/"python",v) for v in ("v4","v5")})
def save():
    tmp=out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(out)
save()
def ref(b,r,m,p):
    mixed=mhc_bmm_2stream(m.to(r.dtype),r)
    update=p.to(b.dtype).unsqueeze(-1)*b.unsqueeze(-2)
    return (mixed+update).flatten(-2)
def compare(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype and a.device==b.device
    same=torch.equal(a,b)
    diff=(a.float()-b.float()).abs()
    return dict(exact=bool(same),max_abs_diff=float(diff.max().item()) if diff.numel() else 0.,
                mismatch_elements=int(torch.count_nonzero(a!=b).item()))
def eager(fn,n=80):
    for _ in range(12):fn()
    torch.cuda.synchronize()
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    t=time.perf_counter();start.record()
    for _ in range(n):fn()
    end.record();end.synchronize()
    return start.elapsed_time(end)*1000/n,(time.perf_counter()-t)*1e6/n
def captured(fn,inner=12,repeats=48):
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        warm=[fn() for _ in range(6)]
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    refs=[]
    with torch.cuda.graph(graph):
        for _ in range(inner):refs.append(fn())
    for _ in range(3):graph.replay()
    torch.cuda.synchronize()
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    t=time.perf_counter();start.record()
    for _ in range(repeats):graph.replay()
    end.record();end.synchronize()
    ev=start.elapsed_time(end)*1000/(inner*repeats)
    wall=(time.perf_counter()-t)*1e6/(inner*repeats)
    # Clone actual replay outputs before graph destruction.
    result=[x.clone() for x in refs]
    torch.cuda.synchronize()
    return ev,wall,result
def inputs(m,scale=1.,dtype=torch.bfloat16,device="cuda",h=4096,s=2):
    r=(torch.randn((m,s,h),device=device)*scale).to(dtype)
    b=(torch.randn((m,h),device=device)*scale).to(dtype)
    mix=torch.randn((m,s,s),device=device,dtype=torch.float32).softmax(-1).contiguous()
    p=(2*torch.randn((m,s),device=device,dtype=torch.float32).sigmoid()).contiguous()
    return b,r,mix,p
def run(name,x,expected_reason=None,grad=False):
    with torch.set_grad_enabled(grad):
        reason=merge._reason(*x)
        row=dict(case=name,shape=[list(t.shape) for t in x],dtype=[str(t.dtype) for t in x],
                 fastpath=reason is None,fallback_reason=reason,expected_reason=expected_reason)
        assert reason==expected_reason,(name,reason,expected_reason)
        a,b=ref(*x),merge.mhc_merge_2stream(*x)
        row.update(compare(a,b))
        row["passed"]=row["exact"]
        if grad:
            da=torch.autograd.grad(a.sum(),x[0],retain_graph=True)[0]
            db=torch.autograd.grad(b.sum(),x[0])[0]
            row["branch_grad_exact"]=bool(torch.equal(da,db))
            row["passed"] &= row["branch_grad_exact"]
        if reason is None:
            f=lambda:ref(*x)
            g=lambda:merge.mhc_merge_2stream(*x)
            v4,v4w=eager(f);v5,v5w=eager(g)
            e4,w4,r4=captured(f);e5,w5,r5=captured(g)
            row.update(v4_eager_us=v4,v5_eager_us=v5,eager_speedup=v4/v5,
                       v4_eager_wall_us=v4w,v5_eager_wall_us=v5w,
                       v4_graph_us=e4,v5_graph_us=e5,graph_speedup=e4/e5,
                       v4_graph_wall_us=w4,v5_graph_wall_us=w5,
                       graph_exact=all(torch.equal(u,v) for u,v in zip(r4,r5)),
                       v4_graph_vs_eager_exact=all(torch.equal(u,a) for u in r4),
                       v5_graph_vs_eager_exact=all(torch.equal(v,b) for v in r5))
            row["passed"] &= row["graph_exact"] and row["v4_graph_vs_eager_exact"] and row["v5_graph_vs_eager_exact"]
        data["cases"].append(row);save()
        print("CASE:",json.dumps(row,ensure_ascii=False),flush=True)
try:
    # Real BF16 fastpath: FP32 mix/post, including extended M=2 and M=512.
    for m in (1,2,4,80,128,512):
        for scale in (.1,1.):
            run(f"BF16_M{m}_scale{scale}",inputs(m,scale))
    b,r,m,p=inputs(4)
    def nc(x):
        return torch.stack((x,x),dim=-1)[...,0]
    for i,label in enumerate(("branch","residual","mix","post")):
        x=[b,r,m,p];x[i]=nc(x[i])
        assert not x[i].is_contiguous()
        run("noncontiguous_"+label,tuple(x),"non_contiguous")
    run("FP32_residual_branch",inputs(4,dtype=torch.float32),"residual_or_branch_dtype")
    run("BF16_mix_post",(b,r,m.to(torch.bfloat16),p.to(torch.bfloat16)),"mix_or_post_dtype")
    run("hidden_1024",inputs(4,h=1024),"residual_shape")
    run("streams_3",inputs(4,s=3),"residual_shape")
    run("cpu",inputs(2,device="cpu",dtype=torch.float32,h=32),"non_cuda_or_hcu")
    run("branch_autograd",(b.clone().requires_grad_(True),r,m,p),"autograd",grad=True)
    # Exercise disabled dispatch without changing the imported historical kernel file.
    old=merge._ENABLED
    try:
        merge._ENABLED=False
        run("disabled_dispatch",(b,r,m,p),"disabled")
    finally:merge._ENABLED=old
    data["completed"]=True
    data["passed"]=all(c["passed"] for c in data["cases"])
    save()
    print("TOTAL",len(data["cases"]),"EXACT",sum(c["exact"] for c in data["cases"]),
          "GRAPH_EXACT",sum(c.get("graph_exact",False) for c in data["cases"]),
          "PASSED",data["passed"],flush=True)
except BaseException as exc:
    data["error"]=repr(exc);save()
    raise
sys.exit(0 if data["passed"] else 1)
