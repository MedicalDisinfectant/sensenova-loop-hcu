#!/usr/bin/env python3
"""Standalone SenseNova V0 benchmark. No input dataset or other benchmark files.

Run after the SGLang service is ready:
    python3 -u bench_sensenova_v0_6cases.py

The only client dependency beyond the standard library is aiohttp.
"""
import asyncio
import os
import csv
import datetime
import json
import random
import statistics
import time
from pathlib import Path

import aiohttp

ROOT = Path(os.environ.get("RUN_DIR", str(Path(__file__).resolve().parents[1] / "runtime")))
BASE = os.environ.get("BASE_URL", "http://127.0.0.1:" + os.environ.get("PORT", "30000")).rstrip("/")
CASES = [(c, n, n) for c in (1, 8, 64) for n in (128, 512)]
TIMEOUT_S = 1800
# Ordinary low-range synthetic IDs, within SenseNova's 248320-token vocabulary.
# The seed is recorded for reproduction; no input data is loaded from disk.
TOKEN_LOW, TOKEN_HIGH = 1000, 9999

FIELDS = (
    "concurrency", "input_len", "output_len", "status",
    "successful_requests", "generated_tokens", "ttft_ms",
    "tpot_ms", "output_tok_s", "duration_s", "error",
)


def log(*args):
    print(*args, flush=True)


async def generate(session, ids, n, request_id):
    start = time.perf_counter()
    first = last = None
    count = 0
    done = False
    prompt_tokens = None
    finish = None
    try:
        payload = {
            "input_ids": ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": n,
                "ignore_eos": True,
            },
            "stream": True,
        }
        async with session.post(BASE + "/generate", json=payload) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:500]}")
            # aiohttp iterates complete newline-delimited SSE lines.
            async for raw in resp.content:
                now = time.perf_counter()
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                obj = json.loads(data)
                if obj.get("error"):
                    raise RuntimeError(str(obj["error"]))
                meta = obj.get("meta_info") or {}
                new_count = meta.get("completion_tokens", count)
                if not isinstance(new_count, int) or not count <= new_count <= n:
                    raise RuntimeError(f"Invalid completion_tokens: {new_count}")
                if new_count > count:
                    if first is None:
                        first = now
                    last = now
                    count = new_count
                if "prompt_tokens" in meta:
                    prompt_tokens = meta["prompt_tokens"]
                if meta.get("finish_reason") is not None:
                    finish = meta["finish_reason"]
        if not done or count != n or prompt_tokens != len(ids):
            raise RuntimeError(
                f"Incomplete response: done={done}, input={prompt_tokens}/{len(ids)}, "
                f"output={count}/{n}, finish={finish}"
            )
        if isinstance(finish, dict) and finish.get("type") != "length":
            raise RuntimeError(f"Unexpected finish_reason: {finish}")
        if first is None or last is None:
            raise RuntimeError("Missing token timestamps")
        return {
            "request_id": request_id, "status": "PASS",
            "generated_tokens": count,
            "ttft_ms": (first - start) * 1000,
            "tpot_ms": (last - first) * 1000 / (n - 1),
            "error": "",
        }
    except Exception as exc:
        return {
            "request_id": request_id, "status": "FAIL",
            "generated_tokens": count,
            "ttft_ms": None, "tpot_ms": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def save_summary(out, rows):
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    def fmt(value):
        return "-" if value is None else f"{value:.2f}"
    lines = [
        "SenseNova V0 BF16 / SGLang HTTP benchmark",
        "C is client concurrency; one batch per case.",
        "",
        f"{'C':>3} {'Input':>6} {'Output':>6} {'Status':>8} "
        f"{'TTFT(ms)':>12} {'TPOT(ms)':>12} {'Output(tok/s)':>14} {'Dur(s)':>10}",
    ]
    for row in rows:
        lines.append(
            f"{row['concurrency']:>3} {row['input_len']:>6} {row['output_len']:>6} "
            f"{row['status']:>8} {fmt(row['ttft_ms']):>12} {fmt(row['tpot_ms']):>12} "
            f"{fmt(row['output_tok_s']):>14} {fmt(row['duration_s']):>10}"
        )
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


async def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = ROOT / ("bench_" + stamp)
    out.mkdir()
    seed = random.SystemRandom().getrandbits(64)
    rng = random.Random(seed)
    (out / "config.json").write_text(json.dumps({
        "base_url": BASE,
        "cases": CASES,
        "rounds": 1,
        "requests_per_case": "equal to concurrency",
        "sampling": {"temperature": 0, "ignore_eos": True},
        "input": "synthetic random token IDs generated in memory",
        "token_id_range_inclusive": [TOKEN_LOW, TOKEN_HIGH],
        "seed": seed,
        "timeout_s": TIMEOUT_S,
        "timing": "client SSE completion-token timestamps",
        "cache_policy": "fresh random prompts; no explicit cache flush",
        "client_warmup": 0,
    }, indent=2) + "\n", encoding="utf-8")
    log("[bench] OUTPUT_DIR:", out)
    rows = [
        dict(concurrency=c, input_len=i, output_len=o, status="PENDING",
             successful_requests=0, generated_tokens=0, ttft_ms=None,
             tpot_ms=None, output_tok_s=None, duration_s=None, error="")
        for c, i, o in CASES
    ]
    save_summary(out, rows)
    timeout = aiohttp.ClientTimeout(total=TIMEOUT_S)
    connector = aiohttp.TCPConnector(limit=64, limit_per_host=64)
    async with aiohttp.ClientSession(
        timeout=timeout, connector=connector, trust_env=False
    ) as session:
        for index, (c, ilen, olen) in enumerate(CASES):
            tag = f"c{c}_{ilen}_{olen}"
            inputs = [
                [rng.randint(TOKEN_LOW, TOKEN_HIGH) for _ in range(ilen)]
                for _ in range(c)
            ]
            log("[bench] START", tag, "requests=", c)
            start = time.perf_counter()
            results = await asyncio.gather(*(
                generate(session, ids, olen, j)
                for j, ids in enumerate(inputs)
            ))
            duration = time.perf_counter() - start
            passed = [x for x in results if x["status"] == "PASS"]
            tokens = sum(x["generated_tokens"] for x in results)
            row = rows[index]
            row.update(
                successful_requests=len(passed),
                generated_tokens=tokens,
                duration_s=round(duration, 6),
            )
            with (out / "request_metrics.jsonl").open("a", encoding="utf-8") as f:
                for item in results:
                    f.write(json.dumps({"case": tag, **item}, ensure_ascii=False) + "\n")
            if len(passed) == c and tokens == c * olen:
                row.update(
                    status="PASS",
                    ttft_ms=round(statistics.mean(x["ttft_ms"] for x in passed), 6),
                    tpot_ms=round(statistics.mean(x["tpot_ms"] for x in passed), 6),
                    output_tok_s=round(tokens / duration, 6),
                )
                log("[bench] DONE", tag)
                log("Successful requests:", len(passed))
                log("Benchmark duration (s):", row["duration_s"])
                log("Total generated tokens:", tokens)
                log("Output token throughput (tok/s):", row["output_tok_s"])
                log("Mean TTFT (ms):", row["ttft_ms"])
                log("Mean TPOT (ms):", row["tpot_ms"])
            else:
                row["status"] = "FAIL"
                row["error"] = next(
                    (x["error"] for x in results if x["status"] == "FAIL"),
                    "Token count mismatch",
                )
                log("[bench] FAIL", tag, row["error"])
            save_summary(out, rows)
            if row["status"] == "FAIL":
                # Do not submit larger loads to a possibly failed server.
                break
    log("\n" + (out / "summary.txt").read_text(encoding="utf-8"))
    log("SUMMARY_CSV:", out / "summary.csv")
    ok = all(row["status"] == "PASS" for row in rows)
    log("V0_BENCH_COMPLETE" if ok else "V0_BENCH_INCOMPLETE")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
