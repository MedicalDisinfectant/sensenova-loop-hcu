# V7 — rocBLAS GEMM Auto-tuning

V7 inherits V6 and changes the rocBLAS configuration database, not the model or system shared object. Historical tuning CSVs contain 23 Custom and 10 Inference cases. The vendor tool, actual tuned database and raw capture are not distributed here; obtain them from your authorized DTK installation or historical archive. CSVs alone cannot regenerate the database exactly.

## Run
From repository root restore V6 using `bash V6/scripts/restore.sh` (requires V0). From V7, set `DTK_ROOT`, `MODEL_PATH` and absolute `TUNED_LIBRARY_DIR` (see config/env.example.sh). Run `bash scripts/verify.sh`, then `bash scripts/start_v6_ab.sh` or `bash scripts/start_v7_ab.sh`. Wait for localhost:30000/health. Run `bash benchmark/run_v7_profling.sh bench v6` or `bench v7` matching the server; `regress` and `profile` are also supported. Stop using the corresponding stop script before switching. These are adapted historical scripts, not hardware-tested here.

Capture: `bash scripts/start_v6_capture.sh` runs a foreground baseline with Layer3 logging. Send representative requests from another terminal. Keep raw capture private. For authorized DTK Auto Tuning use its Custom and Inference modes on captured BF16 shapes, merge configurations per vendor documentation, then verify against config manifests. The original tuner input files and database are missing from this review archive. `validation/verify_gemm.py BENCH_LOG OUTPUT_DIR measure` requires the original compatible bench command format; use separate processes for default/tuned configurations. `validation/audit_gemm_diff.py` requires the historical verification directory layout.

Historical controlled 128/64 C1: throughput 23.688 to 32.935 tok/s; TPOT 39.657 to 27.822 ms. Not remeasured. BF16 rounding differences and generation divergence were observed; no claim of task accuracy equivalence. Runtime evidence records environment and mapped rocBLAS shared object, not proof of every selected solution.
