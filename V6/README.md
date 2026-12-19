# V6 — mHC Front Fusion

SenseNova-Loop-9B / HCU SGLang 0.5.18. Inherits V1–V5. Fuses pre sigmoid, two-stream aggregation, post sigmoid and 20-step log-domain Sinkhorn in one Triton kernel. FP32 logits, BF16 residual, BF16 branch, FP32 mix/post. Pre coefficients round to BF16 before FP32 accumulation. Only tile zero stores mix/post. BLOCK=256 for M<=4, otherwise 1024; four warps. Historical switch SENSENOVA_V7_MHC_FRONT=1. Unsupported inputs fall back to the historical reference.

Restore V0 first according to its README. From V6 run `bash scripts/restore.sh`, `bash scripts/verify.sh`, `bash scripts/verify_v6_mhc_front.sh`, `bash scripts/start_v6.sh`, `bash scripts/wait_ready.sh`, `bash scripts/smoke_test.sh`, `bash scripts/bench_6cases.sh`, `bash scripts/stop_v6.sh`. Set MODEL_PATH if needed.

For A/B restore V5 and V2 runtime trees. Run `bash scripts/start_ab.sh v5`, `bash benchmark/run_v6_profling.sh bench v5` (or regress/profile), `bash scripts/stop_ab.sh v5`; repeat with v6. Run `bash benchmark/collect_ab.sh`. Runtime outputs are private. No new hardware measurements claimed.
