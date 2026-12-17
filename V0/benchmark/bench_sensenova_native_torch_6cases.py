#!/usr/bin/env python3
"""SenseNova-Loop-9B native Transformers/PyTorch BF16 benchmark.

Six cases: static batch sizes 1/8/64, (input, output) = (128,128)/(512,512).
One model on one GPU; no SGLang, no HTTP, no MTP, no torch.compile.
The exact input IDs are saved for a later SGLang client-concurrency comparison.
All timing excludes model loading, warmup, input tensor construction and file IO.
"""
import argparse
import os
import csv
import datetime
import gc
import json
import random
import statistics
import sys
import time
import traceback
from pathlib import Path

CASES = [(c, n, n) for c in (1, 8, 64) for n in (128, 512)]
GIB = 1024 ** 3
METRICS = [
    "duration_s", "ttft_ms", "tpot_ms", "e2e_ms",
    "output_tok_s", "peak_allocated_gib", "peak_reserved_gib",
    "free_before_gib",
]
FIELDS = [
    "round", "concurrency", "input_len", "output_len", "status",
    "expected_requests", "successful_requests", "generated_tokens",
    *METRICS, "error",
]
SUMMARY_FIELDS = [
    "concurrency", "input_len", "output_len", "status",
    "rounds_planned", "rounds_passed", "successful_requests",
    "generated_tokens", *METRICS,
]


def say(*args):
    print(*args, flush=True)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def append_jsonl(path, rows):
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def build_summary(rows, rounds):
    out = []
    for c, ilen, olen in CASES:
        matched = [r for r in rows if
                   (r["concurrency"], r["input_len"], r["output_len"])
                   == (c, ilen, olen)]
        passed = [r for r in matched if r["status"] == "PASS"]
        complete = len(passed) == rounds
        if complete:
            status = "PASS"
        elif not matched:
            status = "PENDING"
        elif len(matched) < rounds:
            status = "INCOMPLETE"
        elif len(passed):
            status = "PARTIAL"
        elif all(r["status"] == "OOM" for r in matched):
            status = "OOM"
        else:
            status = "FAIL"
        result = dict(concurrency=c, input_len=ilen, output_len=olen,
                      status=status, rounds_planned=rounds,
                      rounds_passed=len(passed),
                      successful_requests=sum(r["successful_requests"] for r in matched),
                      generated_tokens=sum(r["generated_tokens"] for r in matched))
        for k in METRICS:
            result[k] = round(statistics.mean(r[k] for r in passed), 6) if complete else None
        out.append(result)
    return out


def save_results(out, rows, rounds):
    summary = build_summary(rows, rounds)
    write_csv(out / "rounds.csv", FIELDS, rows)
    write_csv(out / "summary.csv", SUMMARY_FIELDS, summary)
    write_json(out / "summary.json", summary)
    return summary


class BatchTokenTimer:
    """GenerationMixin streamer protocol, with no text decoding.

    First put() is the prompt. Following puts contain one token per batch row.
    All rows share arrival times because native generate() is a lockstep batch.
    HF transfers streamed tokens to CPU, so the timestamps include that cost.
    """
    def __init__(self, batch, input_len, output_len, tag, progress_every):
        self.batch = batch
        self.input_len = input_len
        self.output_len = output_len
        self.tag = tag
        self.progress_every = progress_every
        self.prompt_seen = False
        self.ended = False
        self.times = []
        self.started = None

    def put(self, value):
        if not self.prompt_seen:
            if tuple(value.shape) != (self.batch, self.input_len):
                raise RuntimeError(f"Unexpected streamer prompt shape: {tuple(value.shape)}")
            self.prompt_seen = True
            return
        now = time.perf_counter()
        if value.numel() != self.batch:
            raise RuntimeError(f"Unexpected streamer step shape: {tuple(value.shape)}")
        self.times.append(now)
        n = len(self.times)
        if self.progress_every and (n == 1 or n % self.progress_every == 0
                                    or n == self.output_len):
            say(f"[decode] {self.tag}: {n}/{self.output_len} "
                f"tokens/request elapsed={now-self.started:.2f}s")

    def end(self):
        self.ended = True

    def metrics(self, finished):
        if not self.ended or len(self.times) != self.output_len:
            raise RuntimeError(
                f"Streamer incomplete: ended={self.ended}, "
                f"steps={len(self.times)}, expected={self.output_len}")
        duration = finished - self.started
        if duration <= 0:
            raise RuntimeError("Non-positive benchmark duration")
        return {
            "duration_s": duration,
            "ttft_ms": (self.times[0] - self.started) * 1000,
            "tpot_ms": (self.times[-1] - self.times[0]) * 1000 / (self.output_len - 1)
                       if self.output_len > 1 else 0.0,
            "e2e_ms": duration * 1000,
            "output_tok_s": self.batch * self.output_len / duration,
        }


def get_text_vocab(tokenizer, model, raw_config):
    # Use actual tokenizer IDs that also have an embedding row.
    # Exclude special/added/multimodal IDs to keep every prompt text-only.
    vocab = tokenizer.get_vocab()
    blocked = set(tokenizer.all_special_ids)
    blocked.update(tokenizer.get_added_vocab().values())

    def block_config(obj):
        if not isinstance(obj, dict):
            return
        for key, value in obj.items():
            if key.endswith("_token_id") or key.endswith("_token_ids"):
                if isinstance(value, int):
                    blocked.add(value)
                elif isinstance(value, list):
                    blocked.update(v for v in value if isinstance(v, int))
            elif isinstance(value, dict):
                block_config(value)

    block_config(raw_config)
    embedding_size = model.get_input_embeddings().num_embeddings
    ids = sorted({v for v in vocab.values()
                  if 0 <= v < embedding_size and v not in blocked})
    if not ids:
        raise RuntimeError("No eligible text token IDs")
    return ids


def make_requests(vocab, seed, rounds):
    rng = random.Random(seed)
    cases = []
    for c, ilen, olen in CASES:
        for r in range(1, rounds + 1):
            records = []
            for i in range(c):
                records.append({
                    "request_id": f"r{r}_c{c}_{ilen}_{olen}_{i:03d}",
                    "round": r, "concurrency": c,
                    "input_len": ilen, "output_len": olen,
                    "input_ids": rng.choices(vocab, k=ilen),
                })
            cases.append((r, c, ilen, olen, records))
    return cases


def classify_error(exc, torch):
    text = str(exc).lower()
    oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
    if (oom_type is not None and isinstance(exc, oom_type)) or (
            "out of memory" in text or "hiperroroutofmemory" in text):
        return "OOM", False
    fatal = any(s in text for s in (
        "illegal memory access", "device-side assert", "vmfault",
        "memory access fault", "unspecified launch failure", "hip error",
        "hiperrorillegaladdress", "device lost", "gpu is lost"))
    return "ERROR", fatal


def generate_batch(torch, model, tokenizer, input_rows, olen, tag, progress_every):
    from transformers import GenerationConfig

    device = torch.device("cuda:0")
    c, ilen = len(input_rows), len(input_rows[0])
    x = torch.tensor(input_rows, dtype=torch.long, device=device)
    mask = torch.ones_like(x)
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    if pad is None:
        pad = 0

    # Fresh greedy configuration: no sampling, beam search or early EOS.
    # min_new_tokens=max_new_tokens forces the exact benchmark length.
    config = GenerationConfig(
        max_new_tokens=olen, min_new_tokens=olen,
        do_sample=False, num_beams=1, num_return_sequences=1,
        use_cache=True, pad_token_id=pad, eos_token_id=eos,
        return_dict_in_generate=False, output_scores=False,
        output_attentions=False, output_hidden_states=False,
    )
    if hasattr(config, "disable_compile"):
        config.disable_compile = True

    timer = BatchTokenTimer(c, ilen, olen, tag, progress_every)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    free, _ = torch.cuda.mem_get_info(device)
    timer.started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            input_ids=x, attention_mask=mask,
            generation_config=config, streamer=timer,
        )
    torch.cuda.synchronize(device)
    finished = time.perf_counter()
    peak_allocated = torch.cuda.max_memory_allocated(device) / GIB
    peak_reserved = torch.cuda.max_memory_reserved(device) / GIB

    # Validation and copying results to disk are outside the timed interval.
    if not isinstance(output, torch.Tensor) or tuple(output.shape) != (c, ilen + olen):
        raise RuntimeError(f"Expected output shape {(c, ilen+olen)}, "
                           f"got {getattr(output, 'shape', None)}")
    if not torch.equal(output[:, :ilen], x):
        raise RuntimeError("Generation did not preserve input token IDs")
    result = timer.metrics(finished)
    result.update(peak_allocated_gib=peak_allocated,
                  peak_reserved_gib=peak_reserved, free_before_gib=free/GIB)
    result = {k: round(v, 6) for k, v in result.items()}
    generated = output[:, ilen:].cpu().tolist()
    return result, generated


def clear_cache(torch):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("MODEL_PATH"), required=not bool(os.environ.get("MODEL_PATH")))
    parser.add_argument("--out-root", default=str(Path(os.environ.get("RUN_DIR", str(Path(__file__).resolve().parents[1] / "runtime"))) / "native_bench"))
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--warmup-tokens", type=int, default=2)
    parser.add_argument("--progress-every", type=int, default=32)
    args = parser.parse_args()
    if args.rounds < 1 or args.warmup_tokens < 1 or args.progress_every < 0:
        parser.error("rounds and warmup-tokens must be positive; progress-every >= 0")

    import torch
    import transformers
    from transformers import AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    if not torch.cuda.is_available():
        raise SystemExit("PREFLIGHT_FAIL: GPU unavailable")
    if not torch.version.hip:
        raise SystemExit("PREFLIGHT_FAIL: expected a HIP/DTK PyTorch build")
    torch.cuda.set_device(0)
    root = Path(args.model).resolve()
    raw_config = json.loads((root / "config.json").read_text())
    if raw_config.get("model_type") != "sensenova_loop":
        raise SystemExit("PREFLIGHT_FAIL: expected model_type=sensenova_loop")

    # In the original Qwen3.5 source the warning alone does not prove
    # that every optional GDN/Conv1D/RMSNorm fast path is disabled.
    names = ("causal_conv1d_fn", "causal_conv1d_update",
             "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule",
             "FusedRMSNormGated")
    missing = [name for name in names if not hasattr(hf, name)]
    active = [name for name in names if getattr(hf, name, None) is not None]
    say("GDN_FAST_SYMBOLS_ACTIVE:", active)
    allowed = {"causal_conv1d_fn", "causal_conv1d_update"}
    unexpected = set(active) - allowed
    print("GDN_CONV1D_SYMBOLS_ACTIVE:", active, flush=True)
    if missing or unexpected:
        raise SystemExit(f"PREFLIGHT_FAIL: cannot confirm pure Torch fallback; "
                         f"unknown={missing}, active={active}. No packages changed.")

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = Path(args.out_root) / f"bench_sensenova_torch_6cases_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    say("[bench] OUTPUT_DIR:", out)
    device_name = torch.cuda.get_device_name(0)
    free, total = torch.cuda.mem_get_info()
    config_log = dict(
        backend="native_transformers_torch", concurrency_mode="static_batch",
        model=str(root), torch=str(torch.__version__),
        transformers=transformers.__version__, hip=str(torch.version.hip),
        gpu=device_name, total_gpu_gib=total/GIB, initial_free_gpu_gib=free/GIB,
        dtype="bfloat16", attention="eager", gdn="native_auto_delta_rule_fallback", gdn_fast_symbols_active=active,
        cache=True, torch_compile=False, cuda_graph=False, mtp=False,
        sampling="greedy", exact_output_length=True,
        input_mode="random_text_token_ids", seed=args.seed,
        rounds=args.rounds, warmup_tokens=args.warmup_tokens,
        requests_per_case="one full batch per round, equal to concurrency",
        cases=[dict(concurrency=c, input_len=i, output_len=o) for c,i,o in CASES],
    )
    write_json(out / "config.json", config_log)
    say(json.dumps(config_log, ensure_ascii=False, indent=2))
    say("[bench] LOAD_TOKENIZER")
    tokenizer = AutoTokenizer.from_pretrained(
        str(root), trust_remote_code=True, local_files_only=True)
    say("[bench] LOAD_MODEL")
    ModelClass = get_class_from_dynamic_module(
        "modeling_sensenova_loop.SenseNovaLoopForConditionalGeneration",
        str(root), local_files_only=True)
    model = ModelClass.from_pretrained(
        str(root), torch_dtype=torch.bfloat16, device_map="cuda:0",
        low_cpu_mem_usage=True, local_files_only=True, attn_implementation="eager")
    model.eval()
    torch.cuda.synchronize()
    attn = getattr(model.model.language_model.config, "_attn_implementation", None)
    if attn != "eager":
        raise SystemExit(f"PREFLIGHT_FAIL: text attention is {attn!r}, not eager")
    say("[bench] MODEL_LOADED allocated_gib=",
        round(torch.cuda.memory_allocated()/GIB, 3))
    vocab = get_text_vocab(tokenizer, model, raw_config)
    say("[bench] ELIGIBLE_TEXT_IDS:", len(vocab))

    cases = make_requests(vocab, args.seed, args.rounds)
    request_file = out / "requests.jsonl"
    for _, _, _, _, records in cases:
        append_jsonl(request_file, records)

    warm_rng = random.Random(args.seed + 1000003)
    rows = []
    save_results(out, rows, args.rounds)
    stop = False

    for r, c, ilen, olen, records in cases:
        tag = f"round{r}_{ilen}_{olen}_c{c}"
        row = dict(round=r, concurrency=c, input_len=ilen, output_len=olen,
                   status="ERROR", expected_requests=c,
                   successful_requests=0, generated_tokens=0,
                   **{k: None for k in METRICS}, error="")
        phase = "cleanup"
        say("\n[bench] START", tag)
        try:
            clear_cache(torch)
            phase = "warmup"
            say("[bench] WARMUP", tag, f"batch={c}, input={ilen}, output={args.warmup_tokens}")
            warm_rows = [warm_rng.choices(vocab, k=ilen) for _ in range(c)]
            generate_batch(torch, model, tokenizer, warm_rows,
                           args.warmup_tokens, tag + "_warmup", 0)
            del warm_rows
            gc.collect()
            phase = "benchmark"
            say("[bench] MEASURE", tag)
            metrics, outputs = generate_batch(
                torch, model, tokenizer, [x["input_ids"] for x in records],
                olen, tag, args.progress_every)
            phase = "save"
            append_jsonl(out / "outputs.jsonl", [
                dict(request_id=req["request_id"], output_ids=generated)
                for req, generated in zip(records, outputs)
            ])
            row.update(metrics, status="PASS", successful_requests=c,
                       generated_tokens=c*olen)
            say("[bench] DONE", tag)
            say("Successful requests:", c)
            say("Benchmark duration (s):", row["duration_s"])
            say("Total generated tokens:", c*olen)
            say("Output token throughput (tok/s):", row["output_tok_s"])
            say("Mean TTFT (ms):", row["ttft_ms"])
            say("Mean TPOT (ms):", row["tpot_ms"])
            say("Peak allocated (GiB):", row["peak_allocated_gib"])
            say("Peak reserved (GiB):", row["peak_reserved_gib"])
        except Exception as exc:
            status, fatal = classify_error(exc, torch)
            row.update(status=status, error=f"{phase}: {type(exc).__name__}: {exc}")
            # Diagnostic peak is meaningful only as a failed-attempt metric,
            # so it stays out of successful benchmark averages.
            say("[bench]", status, tag, row["error"])
            with (out / "errors.log").open("a", encoding="utf-8") as f:
                f.write(f"\n===== {tag} / {phase} =====\n")
                f.write(traceback.format_exc())
            if fatal or phase in ("cleanup", "save"):
                stop = True
        rows.append(row)
        summary = save_results(out, rows, args.rounds)
        if stop:
            say("[bench] STOP: fatal device or IO error; inspect errors.log")
            break

    say("\nSenseNova native Torch BF16 — static batch benchmark")
    say("C    Input   Output  Status       TTFT(ms)     TPOT(ms)     Output(tok/s)  Dur(s)     Peak(GiB)")
    def fmt(v, width):
        return f"{v:>{width}.2f}" if v is not None else f"{'-':>{width}}"
    for item in summary:
        say(f"{item['concurrency']:<4} {item['input_len']:<7} {item['output_len']:<7} "
            f"{item['status']:<12} {fmt(item['ttft_ms'],11)} "
            f"{fmt(item['tpot_ms'],12)} {fmt(item['output_tok_s'],14)} "
            f"{fmt(item['duration_s'],9)} {fmt(item['peak_allocated_gib'],10)}")
    say("ROUND_METRICS_CSV:", out / "rounds.csv")
    say("SUMMARY_CSV:", out / "summary.csv")
    say("SUMMARY_JSON:", out / "summary.json")
    say("REQUESTS_JSONL:", request_file)
    say("[bench] OUTPUT_DIR:", out)
    if all(item["status"] == "PASS" for item in summary):
        say("SENSENOVA_NATIVE_TORCH_6CASES_COMPLETE")
        return 0
    say("SENSENOVA_NATIVE_TORCH_6CASES_INCOMPLETE")
    return 1


if __name__ == "__main__":
    sys.exit(main())
