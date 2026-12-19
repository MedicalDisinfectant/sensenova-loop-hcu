import os
import sys
import json
import shlex
import hashlib
import statistics
from pathlib import Path

import torch

bench = Path(sys.argv[1])
out = Path(sys.argv[2])
mode = sys.argv[3]

out.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)
torch.cuda.set_device(0)

cases = set()

for line in bench.read_text().splitlines():
    if not line.strip():
        continue

    args = shlex.split(line)
    p = dict(zip(args[1::2], args[2::2]))

    if not all(
        p.get(f"--{x}_type") == "bf16_r"
        for x in "abcd"
    ):
        continue

    assert p["-f"] == "gemm_ex"
    assert p["--transposeA"] == "T"
    assert p["--transposeB"] == "N"
    assert p["--compute_type"] == "f32_r"
    assert float(p["--alpha"]) == 1
    assert float(p["--beta"]) == 0

    m, n, k = (int(p[x]) for x in ("-m", "-n", "-k"))

    assert int(p["--lda"]) == k
    assert int(p["--ldb"]) == k
    assert int(p["--ldc"]) == m
    assert int(p["--ldd"]) == m

    cases.add((m, n, k))

assert len(cases) == 33

cases = sorted(cases, key=lambda x: (x[0], x[2], x[1]))

print("GPU:", torch.cuda.get_device_name(0))
print("Torch:", torch.__version__)
print("HIP:", torch.version.hip)
print("Library:", os.getenv("ROCBLAS_TENSILE_LIBPATH", "DEFAULT"))
print("Cases:", len(cases))
print("Mode:", mode)


def digest(t):
    h = hashlib.sha256()
    for chunk in t.split(1024, dim=0):
        h.update(
            chunk.detach().cpu().contiguous()
            .view(torch.int16).numpy().tobytes()
        )
    return h.hexdigest()


def elapsed_us(fn, loops=30, repeats=3):
    samples = []

    for _ in range(repeats):
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(loops):
            fn()

        end.record()
        end.synchronize()

        samples.append(
            start.elapsed_time(end) * 1000 / loops
        )

    return statistics.median(samples), samples


results = []
outputs = {}
current_weight = None

with torch.no_grad():

    for m, n, k in cases:

        key = f"{m}_{n}_{k}"

        if current_weight != (m, k):

            gen = torch.Generator(device="cuda")
            gen.manual_seed(20261127 + m + k)

            w = torch.randn(
                (m, k),
                dtype=torch.bfloat16,
                device="cuda",
                generator=gen,
            )

            wt = w.t()
            current_weight = (m, k)

            if mode == "measure":
                weight_hash = digest(w)

        gen = torch.Generator(device="cuda")
        gen.manual_seed(20261127 + m + n + k)

        x = torch.randn(
            (n, k),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )

        y = torch.empty(
            (n, m),
            dtype=torch.bfloat16,
            device="cuda",
        )

        def op():
            torch.mm(x, wt, out=y)

        op()
        torch.cuda.synchronize()

        if mode == "capture":
            print("CAPTURED", key, flush=True)
            continue

        for _ in range(5):
            op()

        eager_us, eager_samples = elapsed_us(op)
        eager_output = y.cpu().clone()

        # CPU FP64 reference for sampled output columns.
        idx = torch.linspace(
            0, m - 1, steps=16
        ).long().unique()

        ref = (
            x.cpu().double()
            @ w[idx.to(w.device)].cpu().double().t()
        )

        sampled = eager_output[:, idx].double()

        ref_error = (sampled - ref).abs().max().item()

        ref_bf16_exact = torch.equal(
            eager_output[:, idx],
            ref.to(torch.bfloat16),
        )

        # Warm up on a side stream before Graph capture.
        stream = torch.cuda.Stream()

        stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(stream):
            for _ in range(3):
                op()

        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(graph, stream=stream):
            op()

        for _ in range(5):
            graph.replay()

        graph_us, graph_samples = elapsed_us(graph.replay)

        graph_output = y.cpu().clone()

        finite = bool(torch.isfinite(eager_output).all())

        graph_exact = torch.equal(
            eager_output, graph_output
        )

        results.append({
            "key": key,
            "M": m,
            "N": n,
            "K": k,
            "weight_sha256": weight_hash,
            "input_sha256": digest(x),
            "finite": finite,
            "eager_us": eager_us,
            "graph_us": graph_us,
            "eager_samples": eager_samples,
            "graph_samples": graph_samples,
            "graph_eager_exact": graph_exact,
            "sample_fp64_max_abs_error": ref_error,
            "sample_rounded_bf16_exact": ref_bf16_exact,
        })

        outputs[key] = eager_output

        print(
            f"M={m:6d} N={n:3d} K={k:5d} "
            f"EAGER={eager_us:10.3f} us "
            f"GRAPH={graph_us:10.3f} us "
            f"GRAPH_EXACT={graph_exact} "
            f"FINITE={finite}",
            flush=True,
        )

        del graph, stream

if mode == "measure":

    torch.save(outputs, out / "outputs.pt")

    (out / "results.json").write_text(
        json.dumps(results, indent=2)
    )

    maps = Path("/proc/self/maps").read_text()

    libraries = sorted({
        line.split()[-1]
        for line in maps.splitlines()
        if "/librocblas.so" in line
    })

    (out / "loaded_rocblas.txt").write_text(
        "\n".join(libraries) + "\n"
    )

    print("Completed:", len(results))
    print("Finite:", sum(r["finite"] for r in results))
    print(
        "Graph/Eager exact:",
        sum(r["graph_eager_exact"] for r in results)
    )

print("VERIFICATION_RUN_COMPLETE")
