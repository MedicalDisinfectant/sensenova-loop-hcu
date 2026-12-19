#!/usr/bin/env python3
"""Validate and time the actual restored wrapper on the new server."""
import argparse, importlib.util, json, os, socket, time
from pathlib import Path
from check_sources import HERE, MODEL, MANIFEST, check_tree, sha
parser=argparse.ArgumentParser()
parser.add_argument("--out",required=True,type=Path)
args=parser.parse_args()
with socket.socket() as s:
    s.settimeout(2)
    if s.connect_ex(("127.0.0.1",30000))==0:raise SystemExit("STOP: GPU service still listening")
check_tree(HERE/"python","v3")
if os.environ.get("ROCBLAS_TENSILE_LIBPATH"):raise SystemExit("STOP: tuned library configured")
os.environ["SENSENOVA_FUSED_ROUTER_LINEAR"]="1"
os.environ["SENSENOVA_V4_ROUTER_DEBUG"]="0"
import torch, triton
import torch.nn.functional as F
assert torch.cuda.is_available()
torch.manual_seed(20261202)
src=HERE/"python"/MODEL/"sensenova_router_linear_triton.py"
assert sha(src)==MANIFEST["router_sha256"]
spec=importlib.util.spec_from_file_location("v3_router_verified",src)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
assert mod._ENABLED
doc={"gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,"triton":triton.__version__,
     "module_sha256":sha(src),"completed":False,"passed":False,"cases":[]}
def save():
    args.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc,indent=2)+"\n")
    tmp.replace(args.out)
save()
def warm(fn):
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(12):fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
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
    s=torch.cuda.Event(enable_timing=True);e=torch.cuda.Event(enable_timing=True)
    t0=time.perf_counter()
    s.record()
    for _ in range(n):run()
    e.record();e.synchronize()
    wall=(time.perf_counter()-t0)*1e6/divisor
    return s.elapsed_time(e)*1000/divisor,wall
def compare(label,x,w,b,fast,graph=False,perf=False):
    actual=mod._fastpath_ok(x,w,b)
    assert actual==fast,(label,actual,fast)
    ref=F.linear(x,w,b);got=mod.router_linear_8(x,w,b)
    if x.device.type=="cuda":torch.cuda.synchronize()
    assert ref.shape==got.shape and ref.dtype==got.dtype
    rf,gf=ref.float(),got.float()
    err=(rf-gf).abs()
    atol,rtol=(1e-3,3e-3) if x.dtype==torch.float32 else (0.02,0.02)
    def close(y):return bool(torch.allclose(rf,y.float(),atol=atol,rtol=rtol))
    exact=bool(torch.equal(ref,got))
    r={"case":label,"shape":list(x.shape),"dtype":str(x.dtype),"fastpath":actual,
       "atol":atol,"rtol":rtol,"exact":exact,"close":close(got) and (fast or exact),
       "max_abs_diff":float(err.max()),"mean_abs_diff":float(err.mean())}
    if fast:
        r["gate_sigmoid_max_abs_diff"]=float((rf.sigmoid()-gf.sigmoid()).abs().max())
        m=x.numel()//8192
        r["block_k"]=2048 if m<=4 or x.dtype==torch.bfloat16 else 1024
        r["num_warps"]=4
    if graph:
        fn=lambda:mod.router_linear_8(x,w,b)
        warm(fn)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):y=fn()
        for _ in range(3):g.replay()
        torch.cuda.synchronize()
        r["graph_close"]=close(y)
        r["graph_exact"]=bool(torch.equal(ref,y))
    if perf:
        for mode in ("eager","graph"):
            u,uw=measure(lambda:F.linear(x,w,b),mode=="graph")
            v,vw=measure(lambda:mod.router_linear_8(x,w,b),mode=="graph")
            r.update({mode+"_linear_us":u,mode+"_triton_us":v,mode+"_speedup":u/v,
                      mode+"_linear_wall_us":uw,mode+"_triton_wall_us":vw})
    doc["cases"].append(r);save()
    print(json.dumps(r),flush=True)
def gen(m,dtype,scale):
    x=(torch.randn(m,8192,device="cuda")*scale).to(dtype)
    w=(torch.randn(8,8192,device="cuda")*(0.05 if scale<1 else 0.2)).to(dtype)
    b=(torch.randn(8,device="cuda")*0.1).to(dtype)
    return x,w,b
with torch.no_grad():
    for dtype,ms in ((torch.float32,(1,2,4,128,512)),(torch.bfloat16,(1,4,128))):
        for m in ms:
            for scale in (0.01,1.0):
                compare(f"{dtype}_M{m}_scale{scale}",*gen(m,dtype,scale),True,
                        graph=True,perf=(dtype==torch.float32 and scale==1.0))
    x,w,b=gen(6,torch.float32,0.01)
    compare("3d_input",x.view(2,3,8192),w,b,True,graph=True)
    x,w,b=gen(2,torch.float32,1.0)
    compare("bias_none",x,w,None,False)
    compare("noncontiguous_weight",x,torch.randn(8192,8,device="cuda").T,b,False)
    compare("noncontiguous_input",torch.randn(2,16384,device="cuda")[:,::2],w,b,False)
    compare("noncontiguous_bias",x,w,torch.randn(16,device="cuda")[::2],False)
    compare("other_K",x[:,:4096].contiguous(),w[:,:4096].contiguous(),b,False)
    compare("other_N",x,w[:4].contiguous(),b[:4].contiguous(),False)
    compare("1d_input",x[0],w,b,False)
    compare("cpu",x.cpu(),w.cpu(),b.cpu(),False)
    compare("unsupported_dtype",x.cpu().double(),w.cpu().double(),b.cpu().double(),False)
    mod._ENABLED=False
    compare("disabled",x,w,b,False)
    mod._ENABLED=True
with torch.enable_grad():
    x,w,b=gen(1,torch.float32,1.0)
    x.requires_grad_(True)
    compare("autograd_fallback",x,w,b,False)
    y=mod.router_linear_8(x,w,b)
    assert y.requires_grad
    assert torch.equal(torch.autograd.grad(y.sum(),x)[0],
                       torch.autograd.grad(F.linear(x,w,b).sum(),x)[0])
doc["completed"]=True
doc["passed"]=all(r["close"] and r.get("graph_close",True) for r in doc["cases"])
save()
print("V3_ROUTER_VERIFY_PASS" if doc["passed"] else "V3_ROUTER_VERIFY_FAIL")
raise SystemExit(0 if doc["passed"] else 1)
