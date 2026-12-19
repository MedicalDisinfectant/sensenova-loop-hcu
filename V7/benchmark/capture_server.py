#!/usr/bin/env python3
"""Record actual process, flags, environment, sources, and loaded rocBLAS files."""
import sys,os,json,hashlib,urllib.request,re
from pathlib import Path
version=sys.argv[1].upper(); out=Path(sys.argv[2]); root=Path(__file__).resolve().parents[2]
src=root/"V6"/"runtime"/"python"; m=src/"sglang/srt/models"
expected=json.loads((root/"V6/source/source_manifest.json").read_text())
assert version in ("V6","V7"),version
run_dir=Path((root/"V7/runtime"/version.lower()/"latest_dir.txt").read_text().strip()).resolve()
assert run_dir.parent==(root/"V7/runtime"/version.lower()).resolve(),run_dir
expected_pid=int((run_dir/"server.pid").read_text())
(out/"runtime_dir.txt").write_text(str(run_dir)+"\n")
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()
names=expected["versions"]["v6"]
lines=[]
for n,h in names.items():
    assert sha(m/n)==h,(n,"hash mismatch")
    lines.append(f"{h}  {m/n}")
(out/"model_source.sha256").write_text("\n".join(lines)+"\n")
with urllib.request.urlopen("http://127.0.0.1:30000/server_info",timeout=20) as r: info=json.load(r)
(out/"server_info.json").write_text(json.dumps(info,indent=2)+"\n")
for k,v in {"model_path":os.getenv("MODEL_PATH","/SenseNova-Loop-9B"),"dtype":"bfloat16","tp_size":1,"pp_size":1,"attention_backend":"triton","linear_attn_backend":"triton","context_length":2048,"max_running_requests":64,"disable_cuda_graph":False,"random_seed":20261127}.items():
    assert info.get(k)==v,(k,info.get(k),v)
g=info["cuda_graph_config"]; assert g["decode"]["backend"]=="full" and g["decode"]["bs"]==[1,2,4],g
assert g["prefill"]["backend"]=="disabled",g
assert not info.get("enable_torch_compile") and not info.get("speculative_algorithm")
found=[]
for proc in Path("/proc").iterdir():
    if not proc.name.isdigit(): continue
    try:
        cmd=(proc/"cmdline").read_bytes().split(b"\0")
        env=dict(x.decode(errors="replace").split("=",1) for x in (proc/"environ").read_bytes().split(b"\0") if b"=" in x)
        if b"sglang.launch_server" in cmd and str(src) in env.get("PYTHONPATH","").split(":"):
            found.append((int(proc.name),cmd,env))
    except (OSError,ValueError): pass
assert len(found)==1,("expected one server",[(i,c) for i,c,e in found])
pid,cmd,env=found[0]
assert pid==expected_pid and env.get("SENSENOVA_AB_RUN_ID")==str(run_dir),("not controlled A/B service",pid,expected_pid)
for n in ("launch_meta.txt","launch_cmdline.txt"):
    (out/n).write_bytes((run_dir/n).read_bytes())
(out/"server_pid.txt").write_text(str(pid)+"\n")
(out/"server_cmdline.txt").write_text(" ".join(x.decode(errors="replace") for x in cmd if x)+"\n")
keys=[k for k in env if k.startswith(("SENSENOVA_","SGLANG_KV_LAYOUT","SGLANG_USE_HND","ROCBLAS_")) or k in ("PYTHONPATH","HIP_VISIBLE_DEVICES","LD_LIBRARY_PATH","LD_PRELOAD")]
(out/"server_env.txt").write_text("\n".join(k+"="+env[k] for k in sorted(keys))+"\n")
for k,v in {"SENSENOVA_FUSED_SINKHORN":"1","SGLANG_KV_LAYOUT_HCU_FA":"0","SGLANG_USE_HND_KVCACHE":"0"}.items(): assert env.get(k)==v,(k,env.get(k))
assert env.get("HIP_VISIBLE_DEVICES")=="0"
assert env.get("SENSENOVA_DEBUG_BYPASS_MHC","0")=="0"
assert env.get("SENSENOVA_FUSED_BMM")=="1"
assert env.get("SENSENOVA_FUSED_ROUTER_LINEAR")=="1"
assert env.get("SENSENOVA_V5_ROUTER_NORM")=="1"
assert env.get("SENSENOVA_V6_MHC_MERGE")=="1"
assert env.get("SENSENOVA_V7_MHC_FRONT")=="1"
assert env.get("SENSENOVA_V7_MHC_FRONT_DEBUG")=="0"
assert env.get("SENSENOVA_V6_MHC_MERGE_DEBUG")=="0"
assert env.get("SENSENOVA_V5_ROUTER_NORM_DEBUG")=="0"
assert env.get("SENSENOVA_V3_BMM_DEBUG")=="0" and env.get("SENSENOVA_V4_ROUTER_DEBUG")=="0", "DEBUG launch is diagnostic only"
assert env.get("PYTHONPATH")==str(src)
assert not any(env.get(k) for k in ("ROCBLAS_LAYER","ROCBLAS_LOG_BENCH_PATH","ROCBLAS_LOG_TRACE_PATH","ROCBLAS_LOG_PROFILE_PATH"))
expected_lib=str(Path(os.environ["TUNED_LIBRARY_DIR"]).resolve()) if version=="V7" else ""
assert env.get("ROCBLAS_TENSILE_LIBPATH","")==expected_lib, ("wrong rocBLAS database",env.get("ROCBLAS_TENSILE_LIBPATH"),expected_lib)
assert not env.get("ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH")
(out/"library_config.sha256").write_bytes((run_dir/"library_config.sha256").read_bytes())
(out/"tensile_libpath.txt").write_text((expected_lib or "DEFAULT")+"\n")
for k in ("LD_PRELOAD","LD_LIBRARY_PATH"):
    assert not re.search(r"auto_select_test|optimization_configs|library_gpu5|rocblas_tuned",env.get(k,"")),k
# Collect maps from launcher AND descendants (the scheduler owns GPU context).
children={}
for proc in Path("/proc").iterdir():
    if not proc.name.isdigit(): continue
    try:
        text=(proc/"stat").read_text()
        fields=text[text.rfind(")")+2:].split()
        children.setdefault(int(fields[1]),[]).append(int(proc.name))
    except (OSError,ValueError,IndexError): pass
pids=[pid]
for i in pids: pids.extend(children.get(i,[]))
maps=[]; libs=set()
for i in pids:
    try:
        for line in (Path("/proc")/str(i)/"maps").read_text().splitlines():
            if "rocblas" in line.lower():
                maps.append(f"{i} {line}")
                path=line.split(maxsplit=5)[-1]
                if path.startswith("/") and Path(path).is_file(): libs.add(path)
    except OSError: pass
(out/"rocblas_maps.txt").write_text("\n".join(maps)+"\n")
(out/"rocblas_sha256.txt").write_text("\n".join(f"{sha(Path(x))}  {x}" for x in sorted(libs))+"\n")
assert maps and libs,"No hashable loaded rocBLAS files: verify actual scheduler"
# Separate actual mapped shared objects from external configuration data.
so_files=sorted(x for x in libs if Path(x).name.startswith("librocblas.so"))
assert so_files,"No mapped librocblas shared object"
assert all(not re.search(r"auto_select_test|optimization_configs|library_gpu5|rocblas_tuned",x) for x in so_files)
(out/"rocblas_binary.sha256").write_text("\n".join(f"{sha(Path(x))}  {x}" for x in so_files)+"\n")
expected_binary=[l for l in (root/"V7/config/verified_original_library.sha256").read_text().splitlines() if l.split()[-1]=="lib/librocblas.so.4.3"]
assert len(expected_binary)==1
assert all(sha(Path(x))==expected_binary[0].split()[0] for x in so_files)
proc_env=[]
for i in pids:
    proc=Path("/proc")/str(i)
    try:
        m=(proc/"maps").read_text()
        if "/librocblas.so" not in m:continue
        e=dict(x.decode(errors="replace").split("=",1) for x in (proc/"environ").read_bytes().split(b"\0") if b"=" in x)
    except (OSError,ValueError):continue
    actual=e.get("ROCBLAS_TENSILE_LIBPATH","")
    assert actual==expected_lib,(i,actual,expected_lib)
    assert not e.get("ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH")
    assert not any(e.get(k) for k in ("ROCBLAS_LAYER","ROCBLAS_LOG_BENCH_PATH","ROCBLAS_LOG_TRACE_PATH","ROCBLAS_LOG_PROFILE_PATH"))
    proc_env.append(f"{i} {actual or 'DEFAULT'}")
assert proc_env,"No rocBLAS process environment captured"
(out/"rocblas_process_env.txt").write_text("\n".join(proc_env)+"\n")
print("ROCBLAS_TENSILE_LIBPATH",expected_lib or "DEFAULT")
print("ROCBLAS_BINARY_SHA256_PASS")
print("SERVER_VERIFIED",version,pid,"graph",g["decode"],"rocBLAS files",len(libs))
print("FIXED_SERVER_SEED",info["random_seed"],"BMM_DEBUG=0 ROUTER_DEBUG=0 NORM_DEBUG=0")
print("ROUTER_LINEAR_ENABLED",env["SENSENOVA_FUSED_ROUTER_LINEAR"])
print("ROUTER_NORM_ENABLED",env["SENSENOVA_V5_ROUTER_NORM"])

print("MERGE_ENABLED",env["SENSENOVA_V6_MHC_MERGE"])

print("FRONT_ENABLED",env["SENSENOVA_V7_MHC_FRONT"])
