#!/usr/bin/env python3
"""V6/V7 rocBLAS tuning evidence, normalized graph replays, direct Prefill shape attribution,
and explicit correctness/configuration gates. No GPU dependency."""
import argparse,collections as C,gzip,json,statistics,bisect,hashlib,csv,math,re
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument("--section",choices=["all","benchmark","trace","regress","config"],default="all")
p.add_argument("--single-bench",type=Path)
p.add_argument("--single-profile",type=Path)
p.add_argument("--expected-version",choices=["v6","v7"])
for version in ("v6","v7"):
    for kind in ("bench","profile","regress"):
        p.add_argument(f"--{version}-{kind}",type=Path)
a=p.parse_args()
if a.single_profile and not a.expected_version:p.error('--single-profile requires --expected-version')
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
    if "_rms_router_8_fused" in s:return "Fused Router RMS Linear"
    if "_router_linear_tiny_n8" in s:return "Fused Router Linear"
    if "_front_fused" in s:return "Fused Front"
    if "_mhc_merge_epilogue_bf16" in s:return "Fused Merge"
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

def scoped_router(es,gpu_groups,version):
    """Trace one Router forward per wrapper; attribute only same-thread unique GPU correlations.
    In V3 require the exact six-op RMS chain observed in the previous real trace.
    In V4 look for the fused kernel inside the actual new wrapper, and any fallback.
    """
    expected_chain=("aten::copy_","aten::pow","aten::mean","aten::add","aten::rsqrt","aten::mul")
    sort=lambda x:sorted(x,key=lambda e:e["ts"])
    corr=lambda e:e.get("args",{}).get("correlation")
    thread=lambda e:(e["pid"],e["tid"])
    cpu=sort(e for e in es if e.get("cat")=="cpu_op")
    rt=sort(e for e in es if e.get("cat")=="cuda_runtime" and e["name"] in
            ("hipLaunchKernel","hipExtModuleLaunchKernel","hipModuleLaunchKernel"))
    ct=[e["ts"] for e in cpu];rt_ts=[e["ts"] for e in rt]
    wrappers=sort(e for e in es if e.get("cat")=="python_function" and
                  e["name"].endswith(": "+("router_linear_8" if version=="v3" else "router_norm_linear_8")))
    fwds=sort(e for e in es if e.get("cat")=="python_function" and
               re.search(r"sensenova_loop\.py\(\d+\): forward$",e["name"]))
    print("ROUTER_WRAPPERS",version,len(wrappers))
    # Choose innermost containing model forward for each wrapper. In the audited source
    # this is the Router forward, not the enclosing top-level model or decoder forward.
    stats=C.defaultdict(lambda:[0,0.])
    pre_names=C.Counter();pre_gpu_ms=0.;new_count=0;new_ms=0.;chains=C.Counter()
    seen=set();wrapper_gpu_counts=[]
    forward_ids=set();mapping_ok=True
    for w in wrappers:
        containing=[f for f in fwds if thread(f)==thread(w) and
                    f["ts"]<=w["ts"] and w["ts"]+w["dur"]<=f["ts"]+f["dur"]+0.001]
        if not containing:
            mapping_ok=False;continue
        f=min(containing,key=lambda e:e["dur"])
        forward_ids.add((f["pid"],f["tid"],f["ts"]))
        lo,hi=f["ts"],w["ts"]
        ops=[e for e in cpu[bisect.bisect_left(ct,lo):bisect.bisect_left(ct,hi)]
             if thread(e)==thread(w)]
        chain=[]
        for r in rt[bisect.bisect_left(rt_ts,lo):bisect.bisect_left(rt_ts,hi)]:
            c=corr(r)
            if thread(r)!=thread(w) or c is None or c in seen or len(gpu_groups[c])!=1:continue
            ins=[o for o in ops if o["ts"]<=r["ts"]<=o["ts"]+o["dur"]]
            if not ins:continue
            leaf=min(ins,key=lambda o:o["dur"]);ker=gpu_groups[c][0]
            key=(leaf["name"],str(leaf.get("args",{}).get("Input Dims")),ker["name"])
            stats[key][0]+=1;stats[key][1]+=ker["dur"]/1000
            pre_names[ker["name"]]+=1;pre_gpu_ms+=ker["dur"]/1000
            chain.append(leaf["name"]);seen.add(c)
        chains[tuple(chain)]+=1
        inside=[]
        for r in rt[bisect.bisect_left(rt_ts,w["ts"]):bisect.bisect_right(rt_ts,w["ts"]+w["dur"])]:
            c=corr(r)
            if thread(r)!=thread(w) or c is None or c in seen or len(gpu_groups[c])!=1:continue
            ker=gpu_groups[c][0]
            if cat(ker["name"])==("Fused Router Linear" if version=="v3" else "Fused Router RMS Linear"):
                inside.append(ker);seen.add(c)
        wrapper_gpu_counts.append(len(inside))
        new_count+=len(inside);new_ms+=sum(e["dur"] for e in inside)/1000
    print("ROUTER_FORWARD_MATCHED",len(forward_ids))
    for (op,dims,name),(count,t) in sorted(stats.items()):
        print("ROUTER_PRE_OP",op,dims,count,f"{t:.6f}",name)
    for chain,count in chains.items():print("ROUTER_PRE_CHAIN",count," -> ".join(chain) or "(none)")
    print("ROUTER_PRE_ATTRIBUTED",sum(pre_names.values()),f"{pre_gpu_ms:.6f}")
    print("ROUTER_WRAPPER_KERNEL_ATTRIBUTED",new_count,f"{new_ms:.6f}")
    for name,count in sorted(pre_names.items()):print("ROUTER_PRE_GPU_FULL_NAME",count,name)
    good=(mapping_ok and len(wrappers)==len(forward_ids)==96 and new_count==96 and
          all(x==1 for x in wrapper_gpu_counts))
    if version=="v3":good &= chains==C.Counter({expected_chain:96}) and sum(pre_names.values())==576
    elif version=="v4":good &= sum(pre_names.values())==0 and chains==C.Counter({():96})
    print("ROUTER_SCOPE_PASS",bool(good))
    return dict(good=bool(good),pre_names=pre_names,pre_count=sum(pre_names.values()),
                pre_ms=pre_gpu_ms,wrapper_count=new_count,wrapper_ms=new_ms)


def scoped_chain(es,gpu_groups,version,kind):
    """Merge or Router-forward attribution from same-thread Python scopes.
    Unmapped or ambiguous launches fail Merge coverage, not hidden.
    Front is diagnostic only; no V6 measurement or predeclared speedup.
    """
    corr=lambda e:e.get("args",{}).get("correlation")
    thread=lambda e:(e["pid"],e["tid"])
    sort=lambda items:sorted(items,key=lambda e:e["ts"])
    cpu=sort(e for e in es if e.get("cat")=="cpu_op")
    rt=sort(e for e in es if e.get("cat")=="cuda_runtime" and e["name"] in
            ("hipLaunchKernel","hipExtModuleLaunchKernel","hipModuleLaunchKernel"))
    cts=[e["ts"] for e in cpu];rts=[e["ts"] for e in rt]
    py=[e for e in es if e.get("cat")=="python_function"]
    if kind=="merge":
        scopes=sort(e for e in py if re.search(r"sensenova_loop\.py\(\d+\): merge$",e["name"]))
    elif kind=="front_wrapper":
        scopes=sort(e for e in py if re.search(r"sensenova_mhc_front_fused_triton\.py\(\d+\): mhc_front_2stream$",e["name"]))
    else:
        fwds=[e for e in py if re.search(r"sensenova_loop\.py\(\d+\): forward$",e["name"])]
        wrappers=[e for e in py if e["name"].endswith(": router_norm_linear_8")]
        scopes=[]
        for w in wrappers:
            containing=[f for f in fwds if thread(f)==thread(w) and f["ts"]<=w["ts"]
                        and w["ts"]+w["dur"]<=f["ts"]+f["dur"]+.001]
            if containing:scopes.append(min(containing,key=lambda e:e["dur"]))
        scopes=sort(scopes)
    stats=C.defaultdict(lambda:[0,0.])
    chains=C.Counter();seen=set();ambiguous=0
    for w in scopes:
        lo,hi=w["ts"],w["ts"]+w["dur"]
        ops=[e for e in cpu[bisect.bisect_left(cts,lo):bisect.bisect_right(cts,hi)] if thread(e)==thread(w)]
        chain=[]
        for r in rt[bisect.bisect_left(rts,lo):bisect.bisect_right(rts,hi)]:
            if thread(r)!=thread(w):continue
            c=corr(r)
            if c is None or len(gpu_groups[c])!=1:
                ambiguous+=1;continue
            if c in seen:continue
            ker=gpu_groups[c][0]
            inside=[o for o in ops if o["ts"]<=r["ts"]<=o["ts"]+o["dur"]]
            leaf=min(inside,key=lambda e:e["dur"]) if inside else {}
            category=cat(ker["name"])
            op=category if category.startswith("Fused ") else leaf.get("name","unmapped")
            dims=str(leaf.get("args",{}).get("Input Dims"))
            stats[op,dims][0]+=1;stats[op,dims][1]+=ker["dur"]/1000
            chain.append(op);seen.add(c)
        chains[tuple(chain)]+=1
    label={"merge":"MERGE","front":"ROUTER_FORWARD","front_wrapper":"FRONT_WRAPPER"}[kind]
    print(label+"_CALLS",len(scopes))
    for (op,dims),(count,t) in stats.items():
        print(label+"_OP",op,dims,count,f"{t:.6f}")
    for chain,count in chains.items():print(label+"_CHAIN",count," -> ".join(chain))
    count=sum(x[0] for x in stats.values());ms=sum(x[1] for x in stats.values())
    print(label+"_GPU_KERNELS",count)
    print(label+"_GPU_TIME_MS",f"{ms:.6f}")
    print(label+"_AMBIGUOUS_LAUNCHES",ambiguous)
    if kind=="merge":
        expected=("Fused Merge",)
        good=len(scopes)==96 and chains==C.Counter({expected:96}) and count==96*len(expected) and ambiguous==0
        print("MERGE_SCOPE_PASS",good)
    elif kind=="front_wrapper":
        expected_count=0 if version=="v5" else 96
        expected_chains=C.Counter() if version=="v5" else C.Counter({("Fused Front",):96})
        good=len(scopes)==expected_count and chains==expected_chains and count==expected_count and ambiguous==0
        print("FRONT_WRAPPER_SCOPE_PASS",good)
    else:
        old_chain=("Fused Router RMS Linear","aten::sigmoid","aten::sigmoid","aten::mul","Fused Sinkhorn","aten::copy_","Fused BMM")
        expected=old_chain if version=="v5" else ("Fused Router RMS Linear","Fused Front")
        good=len(scopes)==96 and chains==C.Counter({expected:96}) and count==96*len(expected) and ambiguous==0
        print("ROUTER_FORWARD_SCOPE_PASS",good)
        # Actual post-router costs, not subtraction of unrelated global kernels.
        front_count=sum(v[0] for (op,dims),v in stats.items() if op!="Fused Router RMS Linear")
        front_ms=sum(v[1] for (op,dims),v in stats.items() if op!="Fused Router RMS Linear")
        print("POST_ROUTER_DIRECT_COUNT_MS",front_count,f"{front_ms:.6f}")
        return dict(good=good,count=count,ms=ms,calls=len(scopes),ambiguous=ambiguous,
                    post_count=front_count,post_ms=front_ms)
    return dict(good=good,count=count,ms=ms,calls=len(scopes),ambiguous=ambiguous)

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
    router_names=set();router_attr_count=0;router_attr_ms=0.;scope=None;merge_scope=None;front_scope=None;front_wrapper=None
    if stage=="EXTEND":
        if version:
            scope=scoped_router(es,g,"v4")
            good &= scope["good"]
            merge_scope=scoped_chain(es,g,version,"merge")
            good &= merge_scope["good"]
            front_scope=scoped_chain(es,g,version,"front")
            front_wrapper=scoped_chain(es,g,version,"front_wrapper")
            good &= front_scope["good"] and front_wrapper["good"]
            if version in ("v6","v7"):
                # Check that wrapper-exclusive launches account for the same post-router kernels/time.
                same=front_scope["post_count"]==front_wrapper["count"] and abs(front_scope["post_ms"]-front_wrapper["ms"])<1e-6
                print("FRONT_WRAPPER_FORWARD_AGREE",same)
                good &= same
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
        for name in ("router_linear_8","_fastpath_ok","router_norm_linear_8","_reason","_fallback","mhc_bmm_2stream","_supported","mhc_merge_2stream","mhc_front_2stream","_unsupported"):
            x=[e for e in es if e.get("cat")=="python_function" and e["name"].endswith(": "+name)]
            print("CPU_INCLUSIVE",name,len(x),f"{sum(e['dur'] for e in x)/1000:.6f} ms")
        print("NOTE: inclusive CPU events can nest; uncovered kernel intervals do not prove GPU idle or host attribution.")
    print("ROUTER_LINEAR_COUNT_MS_PER_UNIT",cats["Fused Router Linear"][0]/divisor,cats["Fused Router Linear"][1]/divisor)
    print("ROUTER_RMS_FUSED_COUNT_MS_PER_UNIT",cats["Fused Router RMS Linear"][0]/divisor,cats["Fused Router RMS Linear"][1]/divisor)
    print("INHERITED_SINKHORN_COUNT_MS_PER_UNIT",cats["Fused Sinkhorn"][0]/divisor,cats["Fused Sinkhorn"][1]/divisor)
    print("INHERITED_BMM_COUNT_MS_PER_UNIT",cats["Fused BMM"][0]/divisor,cats["Fused BMM"][1]/divisor)
    print("FUSED_MERGE_COUNT_MS_PER_UNIT",cats["Fused Merge"][0]/divisor,cats["Fused Merge"][1]/divisor)
    print("FUSED_FRONT_COUNT_MS_PER_UNIT",cats["Fused Front"][0]/divisor,cats["Fused Front"][1]/divisor)
    expected={"Fused Router Linear":0,"Fused Router RMS Linear":96,"Fused Merge":96}
    if version:
        expected["Fused BMM"]=96 if version=="v5" else 0
        expected["Fused Sinkhorn"]=96 if version=="v5" else 0
        expected["Fused Front"]=0 if version=="v5" else 96
    for label,number in expected.items():
        observed=cats[label][0]/divisor
        # Check every selected replay, not just the average.
        consistent=all(sum(cat(e["name"])==label for e in g[c])==number for c in selected) if stage=="DECODE" else observed==number
        print("EXPECTED_KERNEL_COUNT",label,number,"observed",observed,"consistent",consistent)
        good &= consistent
    if stage=="EXTEND" and version:good &= len(direct)==0 and router_attr_count==0
    print("TRACE_EXPECTATION_PASS",bool(good))
    # Never modify an explicitly supplied historical trace directory.
    if d.resolve().is_relative_to((HERE/"profiles").resolve()):
        with (d/f"v7_analysis_{stage.lower()}_kernels.csv").open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["name","count_per_unit","ms_per_unit","share_pct"])
            for name,(count,t) in sorted(n.items(),key=lambda kv:-kv[1][1]):
                w.writerow([name,count/divisor,t/divisor,100*t/ms])
    return dict(count=sum(v[0] for v in n.values())/divisor,ms=ms/divisor,category=cats,divisor=divisor,
                names=n,steps=steps,router_names=router_names,router_attr_count=router_attr_count,
                router_attr_ms=router_attr_ms,scope=scope,merge_scope=merge_scope,front_scope=front_scope,front_wrapper=front_wrapper,good=bool(good))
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
            print("FIRST_DIVERGENCE_INDEX",prefix,"V6_ID",a[1][prefix],"V7_ID",b[1][prefix])
            for v,r in (("V6",a),("V7",b)):
                if isinstance(r[4],list) and len(r[4])>prefix:print(v,"TOP5_AT_FIRST_DIVERGENCE",r[4][prefix])
        ok &= token_equal and text_equal
    for version,r in (("V6",x),("V7",y)):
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
              "SENSENOVA_FUSED_BMM","SENSENOVA_V3_BMM_DEBUG","SENSENOVA_V4_ROUTER_DEBUG","SENSENOVA_V5_ROUTER_NORM_DEBUG","LD_LIBRARY_PATH","LD_PRELOAD"):
        match=e.get(k)==f.get(k)
        print("ENV",k,repr(e.get(k)),repr(f.get(k)),"MATCH" if match else "DIFFER");ok &= match
    ignore={"SENSENOVA_AB_RUN_ID","ROCBLAS_TENSILE_LIBPATH"}
    other=sorted((set(e)|set(f))-ignore)
    same_other=all(e.get(k)==f.get(k) for k in other)
    for k in other:
        if e.get(k)!=f.get(k):print("UNEXPECTED_ENV_DIFFERENCE",k,repr(e.get(k)),repr(f.get(k)))
    valid=(same_other and e.get("SENSENOVA_V7_MHC_FRONT")==f.get("SENSENOVA_V7_MHC_FRONT")=="1"
           and all(z.get("SENSENOVA_V5_ROUTER_NORM")==z.get("SENSENOVA_FUSED_ROUTER_LINEAR")==z.get("SENSENOVA_FUSED_SINKHORN")==z.get("SENSENOVA_FUSED_BMM")==z.get("SENSENOVA_V6_MHC_MERGE")=="1" for z in (e,f))
           and not e.get("ROCBLAS_TENSILE_LIBPATH") and f.get("ROCBLAS_TENSILE_LIBPATH")==str((HERE.parent/"V7/verified_tuned_library_path.txt").read_text().strip())
           and not any(z.get("ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH") for z in (e,f)))
    print("LIBRARY_ONLY_SWITCH_EXPECTED",valid);ok &= valid
    valid=i.get("random_seed")==j.get("random_seed")==20261127 and all(
        z.get(k)=="0" for z in (e,f) for k in ("SENSENOVA_V3_BMM_DEBUG","SENSENOVA_V4_ROUTER_DEBUG","SENSENOVA_V5_ROUTER_NORM_DEBUG","SENSENOVA_V6_MHC_MERGE_DEBUG","SENSENOVA_V7_MHC_FRONT_DEBUG"))
    print("CONTROLLED_SEED_AND_DEBUG",valid);ok &= valid
    xh=x/"rocblas_binary.sha256";yh=y/"rocblas_binary.sha256"
    valid=xh.is_file() and yh.is_file() and bool(xh.read_text().strip()) and xh.read_text()==yh.read_text()
    print("LOADED_ROCBLAS_BINARY_HASH_MATCH",valid);ok &= valid
    valid=(x/"model_source.sha256").read_text()==(y/"model_source.sha256").read_text()
    print("MODEL_SOURCE_HASH_LIST_MATCH",valid);ok &= valid
    print("TENSILE_LIBRARY_CONFIG", (x/"tensile_libpath.txt").read_text().strip(),"->",(y/"tensile_libpath.txt").read_text().strip())
    print("NOTE: loaded-file hashes do not prove every external database, model weight or runtime state identical.")
    print("CONFIG_AB_PASS",bool(ok))
    return bool(ok)
errors=[]
if a.section in ("all","benchmark"):
    if a.single_bench:bench(a.single_bench)
    else:
        x,t=bench(directory("v6","bench"));y,u=bench(directory("v7","bench"))
        for k in x:print("BENCH_CHANGE",k,"V6",x[k],"V7",y[k],"relative_pct",100*(y[k]/x[k]-1))
        same=all(z==t[0] for z in t+u)
        print("CROSS_VERSION_BENCH_TEXT_IDENTICAL",same)
        print("Benchmark text comparison is not token-level correctness.")
if a.section in ("all","trace"):
    inputs=[(a.expected_version,a.single_profile)] if a.single_profile else [(v,directory(v,"profile")) for v in ("v6","v7")]
    summaries={}
    for v,d in inputs:
        for st in ("EXTEND","DECODE"):
            try:
                r=trace(d,st,v);summaries[v,st]=r
                if not r["good"]:errors.append(f"{v} {st}: unexpected work, coverage or kernel count")
            except Exception as exc:
                errors.append(f"{v} {st}: {exc!r}")
                print("TRACE_ANALYSIS_ERROR",errors[-1])
    if len(inputs)==2:
        for st in ("EXTEND","DECODE"):
            if not all((v,st) in summaries for v in ("v6","v7")):
                errors.append(st+": missing comparison trace");continue
            x,y=[summaries[v,st] for v in ("v6","v7")]
            print("\nV6/V7",st,"count",x["count"],"->",y["count"],"ms",x["ms"],"->",y["ms"])
            same=x["good"] and y["good"] and x["steps"]==y["steps"]
            print("KERNEL_COUNT_CHANGE",y["count"]-x["count"],"(diagnostic; no fixed removal target)")
            if same:
                print("KERNEL_MS_REDUCTION_PERCENT",100*(1-y["ms"]/x["ms"]))
                print("KERNEL_COUNT_REDUCTION_PERCENT",100*(1-y["count"]/x["count"]))
                for label in sorted(set(x["category"])|set(y["category"])):
                    u=x["category"].get(label,[0,0.])
                    v=y["category"].get(label,[0,0.])
                    a_ms=u[1]/x["divisor"];b_ms=v[1]/y["divisor"]
                    print("CATEGORY_AB",label,"COUNT",u[0]/x["divisor"],"->",v[0]/y["divisor"],
                          "MS",f"{a_ms:.6f}","->",f"{b_ms:.6f}",
                          "REDUCTION_PCT",f"{100*(1-b_ms/a_ms):.3f}" if a_ms else "N/A",
                          "SHARE_PCT",f"{100*a_ms/x['ms']:.3f}","->",f"{100*b_ms/y['ms']:.3f}")
            else:
                print("WARNING: incomplete/differing work or scope; do not claim equivalent-work reduction")
                errors.append(st+": controlled comparison not established")
            if st=="EXTEND" and x["front_scope"] and y["front_scope"]:
                u,v=x["front_scope"],y["front_scope"]
                print("ROUTER_FORWARD_DIRECT_COUNT_MS",u["count"],f"{u['ms']:.6f}","->",v["count"],f"{v['ms']:.6f}")
                print("POST_ROUTER_DIRECT_COUNT_MS_AB",u["post_count"],f"{u['post_ms']:.6f}","->",v["post_count"],f"{v['post_ms']:.6f}")
                if same and u["good"] and v["good"] and v["post_ms"]>0:
                    print("FRONT_CHAIN_GPU_SPEEDUP",u["post_ms"]/v["post_ms"],"reduction_pct",100*(1-v["post_ms"]/u["post_ms"]))
            if st=="DECODE":
                print("NOTE: graph-matched fused kernel and counts, not direct Decode ATen shape attribution.")
            print("TOP REMAINING V7 KERNELS WITH V6 EXACT-NAME MATCH")
            for name,(c,t) in sorted(y["names"].items(),key=lambda kv:-kv[1][1])[:20]:
                old=x["names"].get(name)
                print("V6",(old[0]/x["divisor"],old[1]/x["divisor"]) if old else None,
                      "V7",(c/y["divisor"],t/y["divisor"]),name)
if a.section in ("all","regress"):
    if not compare_regress(regress(directory("v6","regress")),regress(directory("v7","regress"))):
        errors.append("fixed-input token/text mismatch")
if a.section in ("all","config"):
    for kind in ("bench","regress","profile"):
        print("\nCONFIG_COMPARISON",kind)
        if not config_compare(directory("v6",kind),directory("v7",kind)):errors.append(f"{kind}: config not matched")
for e in errors:print("EVIDENCE_WARNING",e)
if errors:raise SystemExit(2)
