#!/usr/bin/env python3
"""Same exact token IDs, temperature zero, separate from performance runs."""
import os,sys,json,urllib.request
from pathlib import Path
from transformers import AutoTokenizer
out=Path(sys.argv[1])
tok=AutoTokenizer.from_pretrained(os.environ.get("MODEL_PATH","/SenseNova-Loop-9B"),trust_remote_code=True)
prompts=["Explain why the sky appears blue in two sentences.","计算 17 × 23，并给出简短过程。","Complete the sequence: 2, 4, 8, 16,"]
rows=[]
for i,p in enumerate(prompts):
    ids=tok.encode(p,add_special_tokens=True)
    for repeat in (1,2,3):
        payload={"input_ids":ids,"sampling_params":{"temperature":0,"max_new_tokens":64,"ignore_eos":True},
                 "return_logprob":True,"top_logprobs_num":5}
        req=urllib.request.Request("http://127.0.0.1:30000/generate",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=300) as r: response=json.load(r)
        assert isinstance(response,dict) and "text" in response,response
        meta=response.get("meta_info",{})
        assert meta.get("completion_tokens")==64,meta
        ids_out=response.get("output_ids")
        lps=meta.get("output_token_logprobs")
        assert isinstance(ids_out,list) and len(ids_out)==64,"missing output_ids"
        assert isinstance(lps,list) and len(lps)==64 and [x[1] for x in lps]==ids_out,"missing/misaligned chosen logprobs"
        rows.append(dict(case=i,repeat=repeat,prompt=p,input_ids=ids,response=response))
        (out/"fixed_inputs.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n")
        print("CASE",i,"repeat",repeat,"input_tokens",len(ids),"output_tokens",meta.get("completion_tokens"),flush=True)
print("FIXED_INPUT_COMPLETE")
