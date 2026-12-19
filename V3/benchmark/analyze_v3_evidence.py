#!/usr/bin/env python3
"""V2/V3 evidence, normalized graph replays, direct Prefill shape attribution,
and explicit correctness/configuration gates. No GPU dependency."""
import argparse,collections as C,gzip,json,statistics,bisect,hashlib,csv,math
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]/"runtime/evidence"
if not __debug__: raise SystemExit("Run without -O")
p=argparse.ArgumentParser()
p.add_argument("--section",choices=["all","benchmark","trace","regress","config"],default="all")
p.add_argument("--single-bench",type=Path)
p.add_argument("--single-profile",type=Path)
p.add_argument("--expected-version",choices=["v2","v3"])
for version in ("v2","v3"):
    for kind in ("bench","profile","regress"):
        p.add_argument(f"--{version}-{kind}",type=Path)
a=p.parse_args()
def directory(v,k):
    explicit=getattr(a,v+"_"+k)
    if explicit:return explicit.resolve()
    ptr=HERE/f"latest_{v}_{k}_dir.txt"
    if ptr.is_file():
        d=Path(ptr.read_text().strip())
        return (HERE/d).resolve() if not d.is_absolute() else d.resolve()
    raise SystemExit(f"STOP: missing {v} {k}; collect fresh controlled baseline or explicitly specify --{v}-{k}")
def read(p):return json.loads(p.read_text())
def sha_obj(obj):return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def last_result(f):
    r=json.loads(f.read_text().splitlines()[-1])
    assert r["completed"]==1 and r["input_lens"]==[128] and r["output_lens"]==[64],f
    return r
def bench(d):
    rs=[last_result(d/f"round_{i}.jsonl") for i in (1,2,3)]
    keys=("mean_ttft_ms","mean_tpot_ms","output_throughput","mean_e2e_latency_ms")
    print("BENCHMARK",d)
    print("ROUND    TTFT_MS   TPOT_MS      TOK/S      E2E_MS")
    for i,r in enumerate(rs,1):print(i,*[f"{r[k]:10.3f}" for k in keys])
    med={k:statistics.median(r[k] for r in rs) for k in keys}
    print("MEDIAN",med)
    texts=[r["generated_texts"] for r in rs]
    print("WITHIN_VERSION_TEXT_IDENTICAL",all(t==texts[0] for t in texts))
    print("TEXT_SHA256",sha_obj(texts[0]))
    return med,texts
def cat(n):
    s=n.lower()
    if "_router_linear_tiny_n8" in s:return "Fused Router Linear"
    if "_mhc_mix_2stream" in s:return "Fused BMM"
    if "sinkhorn" in s:return "Fused Sinkhorn"
    if n.startswith("Cijk_"):return "GEMM candidates"
    if "reduce_kernel<" in n:return "Reduction"
    if "elementwise_kernel" in n:return "Elementwise"
    return "Other"
def summary(events):
    out=C.defaultdict(lambda:[0,0.])
    for e in events:
        v=out[e["name"]];v[0]+=1;v[1]+=e["dur"]/1000
    return out
def total(n):return sum(v[1] for v in n.values())
def aggregate_names(n,keys):
    vals=[n[k] for k in keys if k in n]
    return sum(v[0] for v in vals),sum(v[1] for v in vals)
def union_span(events):
    intervals=[]
    for start,end in sorted((e["ts"],e["ts"]+e["dur"]) for e in events):
        if intervals and start<=intervals[-1][1]:intervals[-1][1]=max(intervals[-1][1],end)
        else:intervals.append([start,end])
    span=(intervals[-1][1]-intervals[0][0])/1000
    covered=sum(b-a for a,b in intervals)/1000
    return span,covered
def trace(d,stage,version=None):
    paths=list(d.rglob("*-"+stage+".trace.json.gz"))
    if len(paths)!=1:raise ValueError(f"expected one {stage} trace, found {paths}")
    with gzip.open(paths[0],"rt") as f:es=[e for e in json.load(f)["traceEvents"] if e.get("ph")=="X"]
    gpu=[e for e in es if e.get("cat")=="kernel"]
    assert gpu,paths[0]
    corr=lambda e:e.get("args",{}).get("correlation")
    launches=[e for e in es if e.get("cat")=="cuda_runtime" and e["name"]=="hipGraphLaunch"]
    step_events=[e for e in es if e.get("cat")=="user_annotation" and e["name"].startswith("step[")]
    steps=[e["name"] for e in step_events]
    g=C.defaultdict(list)
    for e in gpu:
        if corr(e) is not None:g[corr(e)].append(e)
    n=summary(gpu);ms=total(n);divisor=1
    print("\nTRACE",d,stage,"gzip/JSON OK","steps",steps,"kernels",len(gpu),"cumulative_ms",f"{ms:.6f}")
    good=True
    if stage=="DECODE":
        ids=[corr(e) for e in launches]
        assert ids and None not in ids and len(set(ids))==len(ids),"missing/duplicate graph correlations"
        counts=[]
        for c in ids:
            k=g.get(c,[])
            print("GRAPH",c,len(k),f"{sum(e['dur'] for e in k)/1000:.6f}")
            if k:counts.append(len(k))
        assert counts,"no graph-matched events"
        modal=C.Counter(counts).most_common(1)[0][0]
        selected=[c for c in ids if len(g.get(c,[]))==modal]
        matched=[e for c in selected for e in g[c]]
        print("GRAPH_COVERAGE","launches",len(ids),"nonempty",len(counts),"modal_count",modal,"selected",len(selected),
              "excluded",len(ids)-len(selected),"unmatched_or_excluded_kernels",len(gpu)-len(matched),
              "unmatched_or_excluded_ms",f"{ms-sum(e['dur'] for e in matched)/1000:.6f}")
        print("NOTE: equal modal counts do not prove lossless profiling.")
        n=summary(matched);ms=total(n);divisor=len(selected)
        good=len(ids)==10 and len(selected)==10 and len(steps)==10 and set(steps)=={"step[DECODE bs=1]"}
    else:
        good=steps==["step[EXTEND bs=1 toks=128]"]
    cats=C.defaultdict(lambda:[0,0.])
    for name,(count,t) in n.items():
        v=cats[cat(name)];v[0]+=count;v[1]+=t
    print("CATEGORY (per replay for DECODE; per trace for EXTEND) COUNT  MS  SHARE%")
    for name,(count,t) in sorted(cats.items(),key=lambda kv:-kv[1][1]):
        print(f"{name:24s} {count/divisor:10.3f} {t/divisor:12.6f} {100*t/ms:8.2f}")
    print("TOP 20 (exact names, normalized per replay for DECODE)")
    for name,(count,t) in sorted(n.items(),key=lambda kv:-kv[1][1])[:20]:
        print(f"{count/divisor:10.3f} {t/divisor:12.6f} {100*t/ms:8.2f}  {name[:160]}")
    router_names=set();router_attr_count=0;router_attr_ms=0.
    if stage=="EXTEND":
        ops=C.defaultdict(list)
        selected_ops={"aten::addmm","aten::bmm","aten::mean","aten::pow","aten::rsqrt"}
        for e in es:
            if e.get("cat")=="cpu_op" and e["name"] in selected_ops:ops[(e["pid"],e["tid"])].append(e)
        for x in ops.values():x.sort(key=lambda e:e["ts"])
        starts={k:[e["ts"] for e in x] for k,x in ops.items()}
        att=C.defaultdict(lambda:[0,0.,C.Counter()])
        seen=set()
        for e in es:
            if e.get("cat")!="cuda_runtime" or e["name"] not in ("hipLaunchKernel","hipExtModuleLaunchKernel","hipModuleLaunchKernel"):continue
            k=(e["pid"],e["tid"]);x=ops.get(k)
            if not x:continue
            i=bisect.bisect_right(starts[k],e["ts"])-1
            if i<0:continue
            op=x[i];c=corr(e)
            if not op["ts"]<=e["ts"]<=op["ts"]+op["dur"] or c is None or len(g[c])!=1 or c in seen:continue
            seen.add(c);ker=g[c][0]
            dims=op.get("args",{}).get("Input Dims")
            key=(op["name"],str(dims))
            v=att[key];v[0]+=1;v[1]+=ker["dur"]/1000;v[2][ker["name"]]+=1
            if op["name"]=="aten::addmm" and isinstance(dims,list) and dims[:3]==[[8],[128,8192],[8192,8]]:
                router_names.add(ker["name"]);router_attr_count+=1;router_attr_ms+=ker["dur"]/1000
        print("ATEN SHAPE ATTRIBUTION (unique runtime correlations)")
        for (name,shape),(count,t,ns) in sorted(att.items()):
            print(name,shape,count,f"{t:.6f}",[(k[:120],v) for k,v in ns.most_common(2)])
        direct=[e for e in es if e.get("cat")=="cpu_op" and e["name"]=="aten::addmm"
                and isinstance(e.get("args",{}).get("Input Dims"),list)
                and e["args"]["Input Dims"][:3]==[[8],[128,8192],[8192,8]]]
        print("ROUTER_ATEN_TARGET_SHAPE_CPU_EVENTS",len(direct))
        print("ROUTER_ADDMM_ATTRIBUTED",router_attr_count,f"{router_attr_ms:.6f} ms")
        for name in sorted(router_names):print("ROUTER_ADDMM_FULL_GPU_NAME",name)
        span,covered=union_span(gpu)
        print("EXTEND_TIMELINE",f"gpu_span_ms={span:.6f}",f"kernel_union_ms={covered:.6f}",
              f"not_covered_by_recorded_kernels_ms={span-covered:.6f}")
        for e in step_events:print("STEP_ANNOTATION",e["name"],f"{e['dur']/1000:.6f} ms")
        for name in ("router_linear_8","_fastpath_ok","mhc_bmm_2stream","_supported"):
            x=[e for e in es if e.get("cat")=="python_function" and e["name"].endswith(": "+name)]
            print("CPU_INCLUSIVE",name,len(x),f"{sum(e['dur'] for e in x)/1000:.6f} ms")
        print("NOTE: inclusive CPU events can nest; uncovered kernel intervals do not prove GPU idle or host attribution.")
    print("ROUTER_NEW_COUNT_MS_PER_UNIT",cats["Fused Router Linear"][0]/divisor,cats["Fused Router Linear"][1]/divisor)
    print("INHERITED_SINKHORN_COUNT_MS_PER_UNIT",cats["Fused Sinkhorn"][0]/divisor,cats["Fused Sinkhorn"][1]/divisor)
    print("INHERITED_BMM_COUNT_MS_PER_UNIT",cats["Fused BMM"][0]/divisor,cats["Fused BMM"][1]/divisor)
    expected={"Fused BMM":192,"Fused Sinkhorn":96}
    if version:expected["Fused Router Linear"]=96 if version=="v3" else 0
    for label,number in expected.items():
        observed=cats[label][0]/divisor
        # Check every selected replay, not just the average.
        consistent=all(sum(cat(e["name"])==label for e in g[c])==number for c in selected) if stage=="DECODE" else observed==number
        print("EXPECTED_KERNEL_COUNT",label,number,"observed",observed,"consistent",consistent)
        good &= consistent
    if stage=="EXTEND" and version=="v2":good &= router_attr_count==96
    if stage=="EXTEND" and version=="v3":good &= len(direct)==0 and router_attr_count==0
    print("TRACE_EXPECTATION_PASS",bool(good))
    # Never modify an explicitly supplied historical trace directory.
    if d.resolve().is_relative_to((HERE/"profiles").resolve()):
        with (d/f"v3_analysis_{stage.lower()}_kernels.csv").open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["name","count_per_unit","ms_per_unit","share_pct"])
            for name,(count,t) in sorted(n.items(),key=lambda kv:-kv[1][1]):
                w.writerow([name,count/divisor,t/divisor,100*t/ms])
    return dict(count=sum(v[0] for v in n.values())/divisor,ms=ms/divisor,category=cats,divisor=divisor,
                names=n,steps=steps,router_names=router_names,router_attr_count=router_attr_count,
                router_attr_ms=router_attr_ms,good=bool(good))
def regress(d):
    rows=read(d/"fixed_inputs.json");assert len(rows)==9
    result={}
    for r in rows:
        x=r["response"];m=x["meta_info"];ids=x.get("output_ids");lp=m.get("output_token_logprobs")
        assert isinstance(ids,list) and len(ids)==64
        assert isinstance(lp,list) and len(lp)==64 and [z[1] for z in lp]==ids
        assert all(isinstance(z[0],(float,int)) and math.isfinite(z[0]) for z in lp),"missing/nonfinite chosen logprobs"
        result[r["case"],r["repeat"]]=(r["input_ids"],ids,x["text"],lp,m.get("output_top_logprobs"))
    assert set(result)=={(i,j) for i in range(3) for j in range(1,4)}
    return result
def compare_regress(x,y):
    ok=True;worst=0.
    for k in sorted(x):
        a,b=x[k],y[k]
        assert a[0]==b[0],("different input IDs",k)
        prefix=next((i for i,(u,v) in enumerate(zip(a[1],b[1])) if u!=v),len(a[1]))
        diffs=[abs(a[3][i][0]-b[3][i][0]) for i in range(prefix)]
        local=max(diffs,default=0.);worst=max(worst,local)
        token_equal=a[1]==b[1];text_equal=a[2]==b[2]
        print("FIXED_INPUT",k,"token_equal",token_equal,"text_equal",text_equal,
              "common_prefix",prefix,"max_abs_aligned_logprob_diff",f"{local:.8g}",
              "mean_abs_aligned_logprob_diff",f"{statistics.mean(diffs) if diffs else 0:.8g}")
        if not token_equal:
            print("FIRST_DIVERGENCE_INDEX",prefix,"V2_ID",a[1][prefix],"V3_ID",b[1][prefix])
            for v,r in (("V2",a),("V3",b)):
                if isinstance(r[4],list) and len(r[4])>prefix:print(v,"TOP5_AT_FIRST_DIVERGENCE",r[4][prefix])
        ok &= token_equal and text_equal
    for version,r in (("V2",x),("V3",y)):
        for i in range(3):
            stable=all(r[i,j][:3]==r[i,1][:3] for j in (2,3))
            print(version,"CASE",i,"repeat_stable",stable);ok &= stable
    print("FIXED_INPUT_TOKEN_TEXT_MATCH",bool(ok),"MAX_ABS_ALIGNED_LOGPROB_DIFF",f"{worst:.8g}")
    print("NOTE: logprob differences are diagnostic, no unapproved tolerance or full-model accuracy claim.")
    return bool(ok)
def env_file(d):
    return dict(line.split("=",1) for line in (d/"server_env.txt").read_text().splitlines() if "=" in line)
def config_compare(x,y):
    i,j=read(x/"server_info.json"),read(y/"server_info.json")
    keys=("model_path","dtype","tp_size","pp_size","attention_backend","linear_attn_backend","context_length",
          "max_running_requests","max_total_num_tokens","mem_fraction_static","disable_cuda_graph","cuda_graph_config",
          "enable_torch_compile","speculative_algorithm","random_seed")
    ok=True
    for k in keys:
        match=k in i and k in j and i[k]==j[k]
        print(k,repr(i.get(k)),repr(j.get(k)),"MATCH" if match else "DIFFER_OR_MISSING");ok &= match
    e,f=env_file(x),env_file(y)
    for k in ("HIP_VISIBLE_DEVICES","SGLANG_KV_LAYOUT_HCU_FA","SGLANG_USE_HND_KVCACHE","SENSENOVA_FUSED_SINKHORN",
              "SENSENOVA_FUSED_BMM","SENSENOVA_V3_BMM_DEBUG","SENSENOVA_V4_ROUTER_DEBUG","LD_LIBRARY_PATH","LD_PRELOAD"):
        match=e.get(k)==f.get(k)
        print("ENV",k,repr(e.get(k)),repr(f.get(k)),"MATCH" if match else "DIFFER");ok &= match
    valid=(e.get("SENSENOVA_FUSED_ROUTER_LINEAR")=="0" and f.get("SENSENOVA_FUSED_ROUTER_LINEAR")=="1")
    print("ROUTER_ONLY_SWITCH_EXPECTED",valid);ok &= valid
    valid=i.get("random_seed")==j.get("random_seed")==20261127 and all(
        z.get(k)=="0" for z in (e,f) for k in ("SENSENOVA_V3_BMM_DEBUG","SENSENOVA_V4_ROUTER_DEBUG"))
    print("CONTROLLED_SEED_AND_DEBUG",valid);ok &= valid
    xh=x/"rocblas_sha256.txt";yh=y/"rocblas_sha256.txt"
    valid=xh.is_file() and yh.is_file() and bool(xh.read_text().strip()) and xh.read_text()==yh.read_text()
    print("LOADED_LIBRARY_HASH_LIST_MATCH",valid);ok &= valid
    print("NOTE: loaded-file hashes do not prove every external database, model weight or runtime state identical.")
    print("CONFIG_AB_PASS",bool(ok))
    return bool(ok)
errors=[]
if a.section in ("all","benchmark"):
    if a.single_bench:bench(a.single_bench)
    else:
        x,t=bench(directory("v2","bench"));y,u=bench(directory("v3","bench"))
        for k in x:print("BENCH_CHANGE",k,"V2",x[k],"V3",y[k],"relative_pct",100*(y[k]/x[k]-1))
        same=all(z==t[0] for z in t+u)
        print("CROSS_VERSION_BENCH_TEXT_IDENTICAL",same)
        print("Benchmark text comparison is not token-level correctness.")
if a.section in ("all","trace"):
    inputs=[(a.expected_version,a.single_profile)] if a.single_profile else [(v,directory(v,"profile")) for v in ("v2","v3")]
    summaries={}
    for v,d in inputs:
        for st in ("EXTEND","DECODE"):
            try:
                r=trace(d,st,v);summaries[v,st]=r
                if not r["good"]:errors.append(f"{v} {st}: unexpected work, coverage or kernel count")
            except Exception as exc:
                errors.append(f"{v} {st}: {exc!r}")
                print("TRACE_ANALYSIS_ERROR",errors[-1])
    if len(inputs)==2 and ("v2","EXTEND") in summaries:
        legacy=summaries["v2","EXTEND"]["router_names"]
        for st in ("EXTEND","DECODE"):
            if not all((v,st) in summaries for v in ("v2","v3")):continue
            x,y=[summaries[v,st] for v in ("v2","v3")]
            print("\nV2/V3",st,"count",x["count"],"->",y["count"],"ms",x["ms"],"->",y["ms"])
            same=x["good"] and y["good"] and x["steps"]==y["steps"]
            if same:print("KERNEL_MS_REDUCTION_PERCENT",100*(1-y["ms"]/x["ms"]))
            else:print("WARNING: incomplete or differing work; do not claim equivalent-work reduction")
            old_count,old_ms=aggregate_names(x["names"],legacy)
            remain_count,remain_ms=aggregate_names(y["names"],legacy)
            new_count,new_ms=y["category"]["Fused Router Linear"]
            old_count/=x["divisor"];old_ms/=x["divisor"]
            remain_count/=y["divisor"];remain_ms/=y["divisor"]
            new_count/=y["divisor"];new_ms/=y["divisor"]
            print("V2_ROUTER_LEGACY_EXACT_NAME_MATCH",old_count,old_ms)
            print("V3_ROUTER_LEGACY_EXACT_NAME_REMAINING",remain_count,remain_ms)
            print("V3_ROUTER_NEW_KERNEL",new_count,new_ms)
            print("DECODE attribution is exact-name evidence from V2 Prefill, not direct Decode ATen shape.")
            if same and legacy and old_count==96 and remain_count==0 and new_count==96 and new_ms>0:
                print("ROUTER_GPU_TIME_SPEEDUP",old_ms/new_ms,"reduction_pct",100*(1-new_ms/old_ms))
            else:
                print("WARNING: inspect router mapping, fallback or coverage before attributing speedup")
                errors.append(f"{st}: router exact-name replacement not fully demonstrated")
            print("TOP REMAINING V3 KERNELS WITH V2 EXACT-NAME MATCH")
            for name,(c,t) in [(n,ct) for n,ct in sorted(y["names"].items(),key=lambda kv:-kv[1][1]) if cat(n)!="Fused Router Linear"][:15]:
                old=x["names"].get(name)
                print("V2",(old[0]/x["divisor"],old[1]/x["divisor"]) if old else None,"V3",(c/y["divisor"],t/y["divisor"]),name[:160])
if a.section in ("all","regress"):
    if not compare_regress(regress(directory("v2","regress")),regress(directory("v3","regress"))):
        errors.append("fixed-input token/text mismatch")
if a.section in ("all","config"):
    for kind in ("bench","regress","profile"):
        print("\nCONFIG_COMPARISON",kind)
        if not config_compare(directory("v2",kind),directory("v3",kind)):errors.append(f"{kind}: config not matched")
for e in errors:print("EVIDENCE_WARNING",e)
if errors:raise SystemExit(2)
