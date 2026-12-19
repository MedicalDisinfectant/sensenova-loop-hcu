#!/usr/bin/env python3
"""Actual V6 Front vs V5 post-router math. Does not change source bytes.
Branch/mix exact, FP32 post historical 3e-6/3e-6 tolerance, BF16 post exact.
Fallbacks and each version's replay vs eager must be exact. Report all metrics.
"""
import argparse,json,os,socket,time,sys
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
for key in ("SENSENOVA_V7_MHC_FRONT","SENSENOVA_V6_MHC_MERGE","SENSENOVA_FUSED_BMM","SENSENOVA_FUSED_SINKHORN","SENSENOVA_V5_ROUTER_NORM"):
    assert os.environ.get(key)=="1",key
assert os.environ.get("SENSENOVA_V7_MHC_FRONT_DEBUG")=="0"
for v in ("v5","v6"):
    for line in check_tree(HERE.parent/v.upper()/"python",v,v=="v6"):print(line,flush=True)
import torch,triton
from sglang.srt.models import sensenova_mhc_front_fused_triton as front
from sglang.srt.models.sensenova_mhc_bmm_triton import mhc_bmm_2stream
from sglang.srt.models.sensenova_mhc_triton import fused_sinkhorn_2stream
from sglang.srt.models.sensenova_mhc_merge_fused_triton import mhc_merge_2stream
assert torch.cuda.is_available()
assert Path(front.__file__).resolve()==HERE/"python"/MODEL/"sensenova_mhc_front_fused_triton.py"
torch.manual_seed(20261202);torch.cuda.manual_seed_all(20261202)
ATOL=RTOL=3e-6
data=dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),triton=str(triton.__version__),
          seed=20261202,completed=False,passed=False,cases=[],post_atol=ATOL,post_rtol=RTOL,
          tolerance_source="historical verify_v7_front.py",
          extra_gate="exact BF16 post cast and exact actual graph-versus-eager; merge propagation diagnostic",
          source_hashes={v:check_tree(HERE.parent/v.upper()/"python",v) for v in ("v5","v6")})
def save():
    tmp=out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(out)
save()
def ref(logits,residual,iterations=20,fixed_identity=False,streams=2,use_fused_sinkhorn=True):
    # Independently reproduce V5 forward after router_norm_linear_8.
    pre=logits[..., :streams].sigmoid()
    post=2*logits[..., streams:2*streams].sigmoid()
    if fixed_identity:
        mix=torch.eye(streams,device=residual.device,dtype=torch.float32)
        mix=mix.expand(*residual.shape[:-2],streams,streams)
    else:
        mix=logits[..., 2*streams:].unflatten(-1,(streams,streams))
        if use_fused_sinkhorn:mix=fused_sinkhorn_2stream(mix,iterations=iterations)
        else:
            for _ in range(iterations):
                mix=mix-torch.logsumexp(mix,dim=-1,keepdim=True)
                mix=mix-torch.logsumexp(mix,dim=-2,keepdim=True)
            mix=mix.exp()
    branch=mhc_bmm_2stream(pre.to(residual.dtype).unsqueeze(-2),residual).squeeze(-2)
    return branch,mix,post
def cmp(a,b,atol=0.,rtol=0.):
    assert a.shape==b.shape and a.dtype==b.dtype and a.device==b.device
    assert bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all()),"nonfinite outputs"
    diff=(a.float()-b.float()).abs()
    return dict(exact=bool(torch.equal(a,b)),close=bool(torch.allclose(a.float(),b.float(),atol=atol,rtol=rtol)),
                max_abs_diff=float(diff.max().item()) if diff.numel() else 0.,
                mismatch_elements=int(torch.count_nonzero(a!=b).item()))
def compare(a,b):
    branch,mix,post=[cmp(x,y,*( (ATOL,RTOL) if i==2 else (0.,0.) )) for i,(x,y) in enumerate(zip(a,b))]
    cast=cmp(a[2].to(torch.bfloat16),b[2].to(torch.bfloat16))
    return dict(branch=branch,mix=mix,post=post,post_bf16=cast,
                historical_pass=branch["exact"] and mix["exact"] and post["close"],
                exact=branch["exact"] and mix["exact"] and post["exact"],
                gate=branch["exact"] and mix["exact"] and post["close"] and cast["exact"])
def exact_tuple(a,b):return all(torch.equal(x,y) for x,y in zip(a,b))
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
    result=[tuple(t.clone() for t in x) for x in refs]
    torch.cuda.synchronize()
    return ev,wall,result

def inputs(m,scale=1.,device="cuda",h=4096,streams=2,identity=False,dtype=torch.bfloat16):
    n=2*streams if identity else 2*streams+streams*streams
    logits=(torch.randn((m,n),device=device,dtype=torch.float32)*scale).contiguous()
    residual=(torch.randn((m,streams,h),device=device,dtype=torch.float32)*scale).to(dtype).contiguous()
    return logits,residual
def run(name,x,expected_reason=None,grad=False,**kw):
    with torch.set_grad_enabled(grad):
        reason=front._unsupported(*x,iterations=kw.get("iterations",20),fixed_identity=kw.get("fixed_identity",False),
                                  streams=kw.get("streams",2),use_fused_sinkhorn=kw.get("use_fused_sinkhorn",True))
        row=dict(case=name,shape=[list(t.shape) for t in x],dtype=[str(t.dtype) for t in x],
                 fastpath=reason is None,fallback_reason=reason,expected_reason=expected_reason,kwargs=kw)
        assert reason==expected_reason,(name,reason,expected_reason)
        f=lambda:ref(*x,**kw)
        g=lambda:front.mhc_front_2stream(*x,**kw)
        a,b=f(),g()
        row.update(compare(a,b));row["passed"]=row["gate"] if reason is None else row["exact"]
        if grad:
            # Local gradient through post only; not a claim that the full inference BMM supports training.
            da=torch.autograd.grad(a[2].sum(),x[0],retain_graph=True)[0]
            db=torch.autograd.grad(b[2].sum(),x[0])[0]
            row["post_grad_exact"]=bool(torch.equal(da,db));row["passed"] &= row["post_grad_exact"]
        if reason is None:
            # Diagnostic of immediate downstream merge with the same residual and a fixed branch.
            # The real model transforms branch through attention/MLP before merge.
            r=x[1]
            fixed_branch=torch.randn((r.shape[0],r.shape[2]),device=r.device,dtype=r.dtype)
            row["merge_propagation_diagnostic"]=cmp(mhc_merge_2stream(fixed_branch,r,a[1],a[2]),
                                                    mhc_merge_2stream(fixed_branch,r,b[1],b[2]))
            v5,v5w=eager(f);v6,v6w=eager(g)
            e5,w5,r5=captured(f);e6,w6,r6=captured(g)
            comparisons=[compare(u,v) for u,v in zip(r5,r6)]
            row.update(v5_eager_us=v5,v6_eager_us=v6,eager_speedup=v5/v6,
                       v5_eager_wall_us=v5w,v6_eager_wall_us=v6w,
                       v5_graph_us=e5,v6_graph_us=e6,graph_speedup=e5/e6,
                       v5_graph_wall_us=w5,v6_graph_wall_us=w6,
                       graph_exact=all(c["exact"] for c in comparisons),
                       graph_gate=all(c["gate"] for c in comparisons),
                       graph_branch_exact=all(c["branch"]["exact"] for c in comparisons),
                       graph_mix_exact=all(c["mix"]["exact"] for c in comparisons),
                       graph_post_close=all(c["post"]["close"] for c in comparisons),
                       graph_post_bf16_exact=all(c["post_bf16"]["exact"] for c in comparisons),
                       graph_post_max_abs_diff=max(c["post"]["max_abs_diff"] for c in comparisons),
                       v5_graph_vs_eager_exact=all(exact_tuple(u,a) for u in r5),
                       v6_graph_vs_eager_exact=all(exact_tuple(v,b) for v in r6))
            row["passed"] &= row["graph_gate"] and row["v5_graph_vs_eager_exact"] and row["v6_graph_vs_eager_exact"]
        data["cases"].append(row);save()
        print("CASE:",json.dumps(row,ensure_ascii=False),flush=True)
try:
    for m in (1,2,4,80,128,512):
        for scale in (.1,1.):
            run(f"BF16_M{m}_scale{scale}",inputs(m,scale))
    l,r=inputs(4)
    def nc(x):return torch.stack((x,x),dim=-1)[...,0]
    # Use real four-channel fixed-identity logits, not an eight-channel proxy.
    run("fixed_identity_4_logits",inputs(4,identity=True),"fixed_identity",fixed_identity=True)
    run("noncontiguous_logits",(nc(l),r),"noncontiguous")
    run("noncontiguous_residual",(l,nc(r)),"noncontiguous")
    run("reference_sinkhorn",(l,r),"reference_sinkhorn_selected",use_fused_sinkhorn=False)
    run("iterations_7",(l,r),"non_default_iterations",iterations=7)
    run("hidden_1024",inputs(4,h=1024),"residual_shape")
    run("FP32_residual",inputs(4,dtype=torch.float32),"dtype")
    run("cpu_reference_sinkhorn",inputs(2,device="cpu",h=32,dtype=torch.float32),
        "reference_sinkhorn_selected",use_fused_sinkhorn=False)
    run("three_stream_reference_sinkhorn",inputs(2,streams=3,h=32),
        "reference_sinkhorn_selected",streams=3,use_fused_sinkhorn=False)
    run("logits_autograd",(l.clone().requires_grad_(True),r),"autograd",grad=True)
    previous=front._ENABLED
    try:
        front._ENABLED=False
        run("disabled_dispatch",(l,r),"disabled")
    finally:front._ENABLED=previous
    data["completed"]=True
    data["passed"]=all(c["passed"] for c in data["cases"])
    save()
    fs=[c for c in data["cases"] if c["fastpath"]]
    fb=[c for c in data["cases"] if not c["fastpath"]]
    print("TOTAL",len(data["cases"]),"FASTPATH",len(fs),"FALLBACK",len(fb),
          "BRANCH_EXACT",sum(c["branch"]["exact"] for c in fs),
          "MIX_EXACT",sum(c["mix"]["exact"] for c in fs),
          "POST_FP32_EXACT",sum(c["post"]["exact"] for c in fs),
          "POST_FP32_CLOSE",sum(c["post"]["close"] for c in fs),
          "POST_BF16_EXACT",sum(c["post_bf16"]["exact"] for c in fs),
          "GRAPH_GATE",sum(c["graph_gate"] for c in fs),
          "FALLBACK_EXACT",sum(c["exact"] for c in fb),
          "PASSED",data["passed"],flush=True)
except BaseException as exc:
    data["error"]=repr(exc);save()
    raise
sys.exit(0 if data["passed"] else 1)
