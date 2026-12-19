#!/usr/bin/env python3
"""New-server verification of actual historical V5-B wrapper, versus new V3 chain."""
import argparse, json, os, socket, time
from pathlib import Path
from check_sources import HERE, MODEL, MANIFEST, check_tree, sha
p=argparse.ArgumentParser()
p.add_argument("--out",required=True,type=Path)
a=p.parse_args()
with socket.socket() as s:
    s.settimeout(2)
    if s.connect_ex(("127.0.0.1",30000))==0:
        raise SystemExit("STOP: inference service still listening")
check_tree(HERE/"runtime/python","v4")
assert not os.environ.get("ROCBLAS_TENSILE_LIBPATH")
assert os.environ.get("SENSENOVA_FUSED_ROUTER_LINEAR")=="1"
assert os.environ.get("SENSENOVA_V5_ROUTER_NORM")=="1"
import torch, triton
import torch.nn.functional as F
from sglang.srt.models import sensenova_router_norm_triton as mod
from sglang.srt.models import sensenova_router_linear_triton as lin
assert Path(mod.__file__).resolve()==(HERE/"runtime/python"/MODEL/"sensenova_router_norm_triton.py").resolve()
assert Path(lin.__file__).resolve()==(HERE/"runtime/python"/MODEL/"sensenova_router_linear_triton.py").resolve()
assert mod._ENABLED and lin._ENABLED
assert torch.cuda.is_available()
torch.manual_seed(20261202)
ATOL,RTOL=1e-3,5e-4
doc={"gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,"triton":triton.__version__,
     "module_sha256":sha(Path(mod.__file__)),"linear_sha256":sha(Path(lin.__file__)),
     "atol":ATOL,"rtol":RTOL,"completed":False,"passed":False,"cases":[]}
def save():
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc,indent=2)+"\n")
    tmp.replace(a.out)
save()
def base(x,w,b,torch_only=False):
    flat=x.float()
    normalized=flat*torch.rsqrt(flat.square().mean(-1,keepdim=True)+1e-6)
    return (F.linear if torch_only else lin.router_linear_8)(normalized,w,b)
def close(x,y):
    return bool(torch.allclose(x,y,atol=ATOL,rtol=RTOL))
def warm(fn):
    s=torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(12):fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
def replay_output(fn):
    warm(fn)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):y=fn()
    for _ in range(3):g.replay()
    torch.cuda.synchronize()
    return y.clone()
def measure(fn,graph):
    warm(fn)
    n=80;divisor=n
    if graph:
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(16):fn()
        for _ in range(3):g.replay()
        torch.cuda.synchronize()
        run=g.replay;n=32;divisor=n*16
    else:run=fn
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    t0=time.perf_counter()
    start.record()
    for _ in range(n):run()
    end.record();end.synchronize()
    return start.elapsed_time(end)*1000/divisor,(time.perf_counter()-t0)*1e6/divisor
def compare(label,x,w,b,reason=None,graph=False,perf=False):
    actual=mod._reason(x,w,b)
    assert actual==reason,(label,actual,reason)
    fast=reason is None
    f=lambda:base(x,w,b)
    g=lambda:mod.router_norm_linear_8(x,w,b)
    ref,got=f(),g()
    assert ref.shape==got.shape and ref.dtype==got.dtype==torch.float32
    e=(ref-got).abs()
    exact=bool(torch.equal(ref,got))
    r={"case":label,"shape":list(x.shape),"dtype":str(x.dtype),"fastpath":fast,
       "fallback_reason":actual,"exact":exact,"close":close(ref,got) and (fast or exact),
       "max_abs_diff":float(e.max()),"mean_abs_diff":float(e.mean()),
       "max_abs_sigmoid_diff":float((ref.sigmoid()-got.sigmoid()).abs().max())}
    # The common mathematical reference is diagnostic as well as a tolerance gate
    # for supported FP32 logits. Do not imply model-level precision is established.
    if fast:
        canonical=base(x,w,b,True)
        r["v3_vs_torch_close"]=close(ref,canonical)
        r["v4_vs_torch_close"]=close(got,canonical)
        r["v3_vs_torch_max_abs"]=float((ref-canonical).abs().max())
        r["v4_vs_torch_max_abs"]=float((got-canonical).abs().max())
        m=x.numel()//8192
        r["block_k"]=2048 if m==1 and x.dtype==torch.bfloat16 else 1024
        r["num_warps"]=4
        # Downstream gate sensitivity: preserve pre/post BF16 boundaries as diagnostics.
        r["pre_bf16_exact"]=bool(torch.equal(ref[...,:2].sigmoid().to(torch.bfloat16),got[...,:2].sigmoid().to(torch.bfloat16)))
        r["post_bf16_exact"]=bool(torch.equal((2*ref[...,2:4].sigmoid()).to(torch.bfloat16),(2*got[...,2:4].sigmoid()).to(torch.bfloat16)))
    if graph:
        rf,gf=replay_output(f),replay_output(g)
        r["graph_close"]=close(rf,gf) and close(ref,gf) and close(ref,rf)
        r["graph_exact"]=bool(torch.equal(rf,gf))
    if perf:
        for mode in ("eager","graph"):
            u,uw=measure(f,mode=="graph")
            v,vw=measure(g,mode=="graph")
            r.update({mode+"_v3_us":u,mode+"_v4_us":v,mode+"_speedup":u/v,
                      mode+"_v3_wall_us":uw,mode+"_v4_wall_us":vw})
    doc["cases"].append(r);save()
    print("CASE:",json.dumps(r),flush=True)
def gen(m,dtype,scale):
    return ((torch.randn(m,8192,device="cuda")*scale).to(dtype),
            (torch.randn(8,8192,device="cuda")*.03).float(),
            (torch.randn(8,device="cuda")*.03).float())
with torch.no_grad():
    for dtype in (torch.bfloat16,torch.float32):
        for m in (1,2,4,80,128,512):
            for scale in (.1,1.):
                compare(f"{dtype}_M{m}_scale{scale}",*gen(m,dtype,scale),graph=True,perf=scale==1.)
    x,w,b=gen(4,torch.bfloat16,.1)
    compare("3d_input",x.view(2,2,8192),w,b,graph=True)
    x,w,b=gen(2,torch.bfloat16,1.)
    compare("noncontiguous_input",torch.randn(2,16384,device="cuda",dtype=x.dtype)[:,::2],w,b,"non_contiguous")
    compare("noncontiguous_weight",x,torch.randn(8192,8,device="cuda").T,b,"non_contiguous")
    compare("noncontiguous_bias",x,w,torch.randn(16,device="cuda")[::2],"non_contiguous")
    compare("fixed_identity_N4",x,w[:4].contiguous(),b[:4].contiguous(),"weight_shape")
    compare("other_K",x[:,:4096].contiguous(),w[:,:4096].contiguous(),b,"input_shape")
    compare("bias_none",x,w,None,"non_tensor")
    compare("1d_input",x[0],w,b,"input_shape")
    compare("cpu",x.cpu(),w.cpu(),b.cpu(),"not_cuda_or_hcu")
    compare("fp16_input",x.half(),w,b,"input_dtype")
    mod._ENABLED=False
    compare("disabled",x,w,b,"disabled")
    mod._ENABLED=True
with torch.enable_grad():
    x,w,b=gen(1,torch.float32,1.)
    x.requires_grad_(True)
    compare("autograd_fallback",x,w,b,"grad_enabled")
    r=base(x,w,b);z=mod.router_norm_linear_8(x,w,b)
    assert torch.equal(torch.autograd.grad(r.sum(),x)[0],torch.autograd.grad(z.sum(),x)[0])
doc["completed"]=True
doc["passed"]=all(r["close"] and r.get("graph_close",True)
                  and r.get("v3_vs_torch_close",True) and r.get("v4_vs_torch_close",True) for r in doc["cases"])
save()
print("V4_ROUTER_RMS_VERIFY_PASS" if doc["passed"] else "V4_ROUTER_RMS_VERIFY_FAIL")
raise SystemExit(0 if doc["passed"] else 1)
