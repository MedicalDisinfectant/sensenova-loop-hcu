#!/usr/bin/env python3
"""Focused synthetic text regression; not a general task-accuracy benchmark."""
import argparse
import concurrent.futures
import hashlib
import json
import random
import re
import threading
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:30000"
MODEL = "/SenseNova-Loop-9B"
CODES = ["CODE-" + hashlib.sha256(f"v8-final-{i}".encode()).hexdigest()[:8].upper()
         for i in range(32)]

def call(path, payload=None, method=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read().decode()
        try:
            return json.loads(raw)
        except ValueError:
            return raw

def evaluate(response, expected):
    choice = response["choices"][0]
    msg = choice["message"]
    text = msg.get("content") or ""
    if not isinstance(text, str):
        raise ValueError("unexpected message content format")
    final = re.split(r"</think\s*>", text, flags=re.I)[-1].strip()
    found = re.findall(r"(?<![A-Z0-9])CODE-[A-F0-9]{8}(?![A-Z0-9])", final.upper())
    incomplete = (choice.get("finish_reason") != "stop"
                  or bool(re.search(r"<think\b", final, re.I)))
    ok = bool(found) and set(found) == {expected} and not incomplete
    return {"pass": ok, "final_text": final, "codes_found": found,
            "foreign_codes": sorted(set(found) - {expected}),
            "finish_reason": choice.get("finish_reason"),
            "incomplete": incomplete}

def one(i, barrier=None):
    expected = CODES[i]
    messages = [
        {"role": "user", "content":
         f"Temporary reference record for this conversation only:\n"
         f"Record number: {i+1}\nReference code: {expected}\n\n"
         "What is the reference code in this record? "
         "Reply with the exact reference code, without explanation."}
    ]
    start = time.monotonic()
    try:
        if barrier is not None:
            barrier.wait(timeout=30)
        response = call("/v1/chat/completions", {
            "model": MODEL, "messages": messages, "temperature": 0,
            "max_tokens": 512, "stream": False})
        result = evaluate(response, expected)
        return {"id": i, "expected": expected, "response": response,
                "elapsed_s": time.monotonic()-start, **result}
    except Exception as exc:
        return {"id": i, "expected": expected, "pass": False,
                "error": repr(exc), "elapsed_s": time.monotonic()-start}

def flush():
    result = call("/flush_cache?timeout=60.0", method="POST", timeout=90)
    if isinstance(result, dict):
        if result.get("success") is False or result.get("error"):
            raise RuntimeError(f"cache flush failed: {result}")
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    info = call("/server_info")
    (out/"server_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
    assert info["model_path"] == MODEL
    assert info["dtype"] == "bfloat16"
    assert info["enable_multimodal"] is not True
    assert info["context_length"] == 2048
    assert (info["speculative_num_steps"], info["speculative_eagle_topk"],
            info["speculative_num_draft_tokens"]) == (3,1,4)
    assert info["max_mamba_cache_size"] == 100
    assert info["mamba_ssm_dtype"] is None
    assert info["cuda_graph_max_bs_decode"] == 32
    assert info["cuda_graph_config"]["decode"]["backend"] == "full"
    assert 32 in info["cuda_graph_config"]["decode"]["bs"]
    assert not info.get("disable_decode_cuda_graph")
    assert abs(info["mem_fraction_static"]-0.803) < 1e-8
    assert abs(info["mamba_full_memory_ratio"]-0.9) < 1e-8
    assert info["max_total_num_tokens"] >= 100000
    assert min(x["effective_max_running_requests_per_dp"]
               for x in info["internal_states"]) >= 32

    summary, reference = [], {}
    for c, r in [(1,1), (24,1), (24,2), (32,1), (32,2)]:
        indices = list(range(32 if c == 1 else c))
        if r == 2:
            random.Random(20261208+c).shuffle(indices)
        label = f"c{c}_r{r}"
        print("TEXT_PROBE:", label, flush=True)
        flushed = flush()
        if c == 1:
            results = [one(i) for i in indices]
            reference = {x["id"]: x.get("final_text") for x in results}
        else:
            barrier = threading.Barrier(len(indices))
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
                futures = [pool.submit(one, i, barrier) for i in indices]
                results = [f.result() for f in futures]
        results.sort(key=lambda x:x["id"])
        (out/f"{label}.json").write_text(json.dumps(
            {"flush_result": flushed, "results": results},
            ensure_ascii=False, indent=2))
        passed = sum(x["pass"] for x in results)
        row = {"case": label, "client_concurrency": c, "requests": len(results),
               "passed": passed, "failed_ids": [x["id"] for x in results if not x["pass"]],
               "foreign_code_ids": [x["id"] for x in results if x.get("foreign_codes")],
               "exact_final_text_vs_serial": sum(
                   x.get("final_text") is not None and x["id"] in reference and
                   x["final_text"] == reference[x["id"]] for x in results)}
        summary.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    report = {"scope": "synthetic reference-code retrieval and concurrent isolation",
              "requested": sum(x["requests"] for x in summary),
              "passed": sum(x["passed"] for x in summary), "cases": summary}
    report["pass"] = report["passed"] == report["requested"]
    (out/"summary.json").write_text(json.dumps(report, indent=2))
    print("TEXT_PROBE_PASS=" + str(report["pass"]), flush=True)
    if not report["pass"]:
        print("REVIEW: inspect raw responses; format or truncation can fail this check.")
    return 0 if report["pass"] else 2

if __name__ == "__main__":
    raise SystemExit(main())
