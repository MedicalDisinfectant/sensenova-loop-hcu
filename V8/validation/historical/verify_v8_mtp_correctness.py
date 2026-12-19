#!/usr/bin/env python3
"""V7/V8 controlled functional regression; not a performance benchmark."""
import argparse
import base64
import concurrent.futures as cf
import io
import json
import time
from pathlib import Path

import requests

CASES = [
    ("sky", "请解释为什么天空是蓝色的，并介绍瑞利散射的基本原理。", 64),
    ("math", "请计算17乘以23，并简要说明计算过程。", 64),
    ("sequence", "数列2、4、8、16的下一项是什么？请说明规律。", 64),
    ("edge1", "请用一句话介绍北京。", 1),
    ("edge2", "请用一句话介绍上海。", 2),
    ("edge3", "请用一句话介绍广州。", 3),
    ("edge5", "请用一句话介绍深圳。", 5),
    ("long", "请介绍计算机处理器、内存、存储和网络各自的作用。", 128),
]
PARALLEL = [
    ("session_a", "甲会话：请解释海水为什么是咸的。", 64),
    ("session_b", "乙会话：请介绍斐波那契数列。", 64),
    ("session_c", "丙会话：请说明植物如何进行光合作用。", 64),
    ("session_d", "丁会话：请介绍计算机二进制表示。", 64),
]

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def get_ids(data):
    ids = data.get("output_ids")
    if isinstance(ids, list) and all(isinstance(x, int) for x in ids):
        return ids
    entries = data.get("meta_info", {}).get("output_token_logprobs")
    if isinstance(entries, list) and entries and all(
        isinstance(x, (tuple, list)) and len(x) >= 2 and isinstance(x[1], int)
        for x in entries
    ):
        return [x[1] for x in entries]
    return None

def run(args):
    url = args.url.rstrip("/")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    r = requests.get(url + "/health", timeout=30)
    r.raise_for_status()
    info = requests.get(url + "/get_server_info", timeout=30)
    info.raise_for_status()
    dump(out / "server_info.json", info.json())
    models = requests.get(url + "/v1/models", timeout=30)
    models.raise_for_status()
    model = models.json()["data"][0]["id"]
    rows = []

    def generate(case, group, repeat):
        name, prompt, n = case
        payload = {
            "text": prompt, "return_logprob": True,
            "sampling_params": {
                "temperature": 0, "max_new_tokens": n, "ignore_eos": True
            },
        }
        row = dict(group=group, case=name, repeat=repeat, expected_tokens=n)
        t0 = time.monotonic()
        try:
            r = requests.post(url + "/generate", json=payload, timeout=300)
            r.raise_for_status()
            data = r.json()
            meta = data.get("meta_info", {})
            ids = get_ids(data)
            count = meta.get("completion_tokens")
            text = data.get("text")
            row.update(data=data, text=text, ids=ids, completion_tokens=count,
                       token_ids_complete=ids is not None and len(ids)==n,
                       ok=count==n and isinstance(text, str))
        except Exception as e:
            row.update(ok=False, error=repr(e))
        row["seconds"] = time.monotonic()-t0
        print(group, name, repeat, "OK" if row["ok"] else "FAIL",
              "tokens=", row.get("completion_tokens"), flush=True)
        return row

    def chat(name, messages, repeat):
        row = dict(group="chat", case=name, repeat=repeat)
        try:
            r = requests.post(url + "/v1/chat/completions", json={
                "model": model, "messages": messages, "temperature": 0,
                "max_tokens": 64, "stream": False,
            }, timeout=300)
            r.raise_for_status()
            data = r.json()
            choice = data["choices"][0]
            text = choice["message"]["content"]
            row.update(data=data, text=text, ids=None,
                       ok=isinstance(text, str) and bool(text.strip()))
        except Exception as e:
            row.update(ok=False, error=repr(e))
        print("chat", name, repeat, "OK" if row["ok"] else "FAIL", flush=True)
        return row

    def checkpoint():
        dump(out / "results.json", {"version": args.version, "rows": rows})

    for case in CASES:
        for i in range(1, 4):
            rows.append(generate(case, "fixed", i))
            checkpoint()

    for case in PARALLEL:
        rows.append(generate(case, "serial_reference", 1))
    checkpoint()
    # Four different requests are submitted concurrently; two repeated waves.
    for i in range(1, 3):
        with cf.ThreadPoolExecutor(max_workers=4) as executor:
            rows.extend(executor.map(lambda c: generate(c, "concurrent", i), PARALLEL))
        checkpoint()

    # Identical history is supplied to both versions, rather than feeding
    # version-specific answers back into the second turn.
    messages = [
        {"role":"user","content":"请记住本次对话的代号是青松，数字是37。"},
        {"role":"assistant","content":"好的，我记住了。"},
        {"role":"user","content":"刚才的代号和数字是什么？请简短回答。"},
    ]
    for i in range(1, 3):
        rows.append(chat("history", messages, i))
        checkpoint()

    # A deterministic synthetic image avoids external assets.
    try:
        from PIL import Image
        image = Image.new("RGB", (224, 224), (255, 0, 0))
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        messages = [{"role":"user","content":[
            {"type":"image_url","image_url":{"url":uri}},
            {"type":"text","text":"这张图片的主要颜色是什么？只回答颜色。"},
        ]}]
        for i in range(1, 3):
            rows.append(chat("red_image", messages, i))
            checkpoint()
    except ImportError:
        rows.append(dict(group="chat",case="red_image",repeat=1,ok=False,
                         error="Pillow unavailable; multimodal test not executed"))
        checkpoint()

    verify_rows = []
    for row in rows:
        meta = row.get("data", {}).get("meta_info", {})
        fields = {k:v for k,v in meta.items()
                  if any(w in k.lower() for w in ("spec", "accept", "draft", "verify"))}
        if fields:
            verify_rows.append(dict(group=row["group"],case=row["case"],
                                    repeat=row["repeat"],metrics=fields))
    dump(out / "mtp_metrics.json", verify_rows)
    print("FUNCTIONAL_REQUESTS:", sum(bool(r["ok"]) for r in rows), "/", len(rows))
    print("MTP_METRIC_ROWS:", len(verify_rows))
    print("RESULT_DIR:", out)
    if not all(r["ok"] for r in rows):
        raise SystemExit(2)

def compare(args):
    a = json.loads(Path(args.v7).read_text())["rows"]
    b = json.loads(Path(args.v8).read_text())["rows"]
    def index(rows):
        return {(r["group"],r["case"],r["repeat"]):r for r in rows}
    aa,bb=index(a),index(b)
    details=[]
    for k in sorted(set(aa)|set(bb)):
        x,y=aa.get(k),bb.get(k)
        if not x or not y or not x["ok"] or not y["ok"]:
            details.append(dict(key=k,status="MISSING_OR_FAILED"))
            continue
        xi,yi=x.get("ids"),y.get("ids")
        token_equal=None
        prefix=None
        if x.get("token_ids_complete") and y.get("token_ids_complete"):
            token_equal=xi==yi
            prefix=0
            for u,v in zip(xi,yi):
                if u!=v: break
                prefix+=1
        details.append(dict(key=k,status="COMPARED",text_equal=x["text"]==y["text"],
                            token_equal=token_equal,common_prefix=prefix))
    stability=[]
    for label,rows in [("v7",a),("v8",b)]:
        idx=index(rows)
        for r in rows:
            if r["group"]=="fixed" and r["repeat"]>1:
                ref=idx.get(("fixed",r["case"],1))
            elif r["group"]=="concurrent":
                ref=idx.get(("serial_reference",r["case"],1))
            elif r["group"]=="chat" and r["repeat"]>1:
                ref=idx.get(("chat",r["case"],1))
            else:
                continue
            ok=bool(ref and ref["ok"] and r["ok"])
            te=ref["text"]==r["text"] if ok else None
            ie=(ref["ids"]==r["ids"] if ok and ref.get("token_ids_complete")
                and r.get("token_ids_complete") else None)
            stability.append(dict(version=label,group=r["group"],case=r["case"],
                                  repeat=r["repeat"],ok=ok,text_equal=te,token_equal=ie))
    result=dict(cross_version=details,within_version=stability)
    dump(Path(args.out),result)
    for group,rs in [("CROSS_VERSION",details),("WITHIN_VERSION",stability)]:
        for field in ("text_equal","token_equal"):
            values=[r.get(field) for r in rs if r.get(field) is not None]
            print(group,field,sum(values),"/",len(values),
                  "unavailable_or_failed=",len(rs)-len(values))
    for r in details:
        if r.get("status")!="COMPARED" or r.get("text_equal") is False or r.get("token_equal") is False:
            print("DIFF",json.dumps(r,ensure_ascii=False))
    for r in stability:
        if not r["ok"] or r["text_equal"] is False or r["token_equal"] is False:
            print("STABILITY_DIFF",json.dumps(r,ensure_ascii=False))
    print("REPORT:",args.out)
    print("NOTE: strict differences are diagnostics; task accuracy not evaluated.")

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="cmd",required=True)
    r=sub.add_parser("run")
    r.add_argument("--version",choices=["v7","v8"],required=True)
    r.add_argument("--url",default="http://127.0.0.1:30000")
    r.add_argument("--out",required=True)
    c=sub.add_parser("compare")
    c.add_argument("--v7",required=True)
    c.add_argument("--v8",required=True)
    c.add_argument("--out",required=True)
    args=parser.parse_args()
    (run if args.cmd=="run" else compare)(args)
