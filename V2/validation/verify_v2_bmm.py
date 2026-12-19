#!/usr/bin/env python3
"""Test the actual restored wrapper, not a separately implemented candidate."""
import argparse,importlib.util,json,os,socket,hashlib,time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("--out",required=True,type=Path)
a=p.parse_args()
if os.environ.get("ROCBLAS_TENSILE_LIBPATH"): raise SystemExit("STOP: tuned library set")
with socket.socket() as s:
    if s.connect_ex(("127.0.0.1",30000))==0: raise SystemExit("STOP: live service on port 30000")
os.environ["SENSENOVA_FUSED_BMM"]="1"
os.environ["SENSENOVA_V3_BMM_DEBUG"]="0"
import torch,triton
assert torch.cuda.is_available()
torch.manual_seed(20261202)
src=Path(__file__).resolve().parents[1]/"runtime/python/sglang/srt/models/sensenova_mhc_bmm_triton.py"
spec=importlib.util.spec_from_file_location("v2_bmm_verified",src)
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
records=[]
def timing(fn,graph=False):
    # Warm up the actual wrapper and library on a side stream before capture.
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(12): fn()
    torch.cuda.current_stream().wait_stream(stream); torch.cuda.synchronize()
    n=80
    if graph:
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(16): fn()
        for _ in range(3): g.replay()
        torch.cuda.synchronize()
        run=g.replay; n=32; divisor=n*16
    else: run=fn; divisor=n
    start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n): run()
    end.record(); end.synchronize()
    return 1000*start.elapsed_time(end)/divisor
def compare(label,w,x,fast,perf=False):
    assert mod._supported(w,x)==fast,label
    fn=lambda:mod.mhc_bmm_2stream(w,x)
    ref=torch.bmm(w,x); got=fn(); torch.cuda.synchronize()
    assert got.dtype==ref.dtype and got.shape==ref.shape
    def close(a,b): return bool(torch.allclose(a.float(),b.float(),atol=0.015,rtol=0.015))
    r=dict(case=label,shape_w=list(w.shape),shape_x=list(x.shape),dtype=str(x.dtype),fastpath=fast,
           close=close(ref,got),exact=bool(torch.equal(ref,got)),max_abs=float((ref.float()-got.float()).abs().max()))
    if fast:
        g=torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(g): y=fn()
        g.replay(); torch.cuda.synchronize()
        r["graph_close"]=close(ref,y)
    if perf:
        for mode in ("eager","graph"):
            b=timing(lambda:torch.bmm(w,x),mode=="graph")
            t=timing(fn,mode=="graph")
            r[mode+"_bmm_us"]=b; r[mode+"_triton_us"]=t; r[mode+"_speedup"]=b/t
    records.append(r); print(json.dumps(r),flush=True)
    a_path=a.out
    a_path.parent.mkdir(parents=True,exist_ok=True)
    a_path.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,triton=triton.__version__,
          module_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),cases=records,completed=False),indent=2)+"\n")
for m in (1,2,4,128):
    for rows in (1,2):
        x=torch.randn((m,2,4096),device="cuda",dtype=torch.bfloat16)
        for scheme in ("softmax","signed"):
            w=torch.randn((m,rows,2),device="cuda")
            if scheme=="softmax": w=w.softmax(-1)
            compare(f"M{m}_R{rows}_{scheme}",w.bfloat16().contiguous(),x,True,scheme=="softmax")
compare("noncontiguous",torch.randn(4,2,2,device="cuda",dtype=torch.bfloat16),torch.randn(4,2,8192,device="cuda",dtype=torch.bfloat16)[...,::2],False)
compare("non4096",torch.randn(1,1,2,device="cuda",dtype=torch.bfloat16),torch.randn(1,2,3072,device="cuda",dtype=torch.bfloat16),False)
compare("fp32",torch.randn(1,1,2,device="cuda"),torch.randn(1,2,4096,device="cuda"),False)
mod._ENABLED=False
compare("disabled",torch.randn(1,2,2,device="cuda",dtype=torch.bfloat16),torch.randn(1,2,4096,device="cuda",dtype=torch.bfloat16),False)
passed=all(r["close"] and r.get("graph_close",True) for r in records)
doc=json.loads(a.out.read_text()); doc.update(completed=True,passed=passed)
a.out.write_text(json.dumps(doc,indent=2)+"\n")
print("V2_BMM_VERIFY_PASS" if passed else "V2_BMM_VERIFY_FAIL")
raise SystemExit(0 if passed else 1)
