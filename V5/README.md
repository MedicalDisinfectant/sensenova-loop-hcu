# V5 — mHC Merge Fusion

SenseNova-Loop-9B / HCU SGLang 0.5.18. V5 inherits V1–V4 and fuses residual BMM, post multiplication and addition. The fast path preserves BF16 rounding boundaries; branch/residual BF16, mix/post FP32, contiguous same-device tensors, hidden size 4096, no active autograd. Historical switch `SENSENOVA_V6_MHC_MERGE=1` is intentional. Block 256 for M<=4, otherwise 1024; four warps. Fallback retains previous computation.

From V5, set MODEL_PATH if needed. Restore V0 first according to its README; then `bash scripts/restore.sh`, `bash scripts/verify.sh`, `bash scripts/verify_v5_mhc_merge.sh`, `bash scripts/start_v5.sh`, `bash scripts/wait_ready.sh`, `bash scripts/smoke_test.sh`, `bash scripts/bench_6cases.sh`, `bash scripts/stop_v5.sh`.

For matched V4/V5 comparisons restore V4 and V2 runtime trees too. Use `bash scripts/start_ab.sh v4` (or v5), then `bash benchmark/run_v5_profling.sh bench v4` (or regress/profile and matching version), stop with `bash scripts/stop_ab.sh v4`. Repeat for v5. `bash benchmark/collect_ab.sh` summarizes evidence. Runtime outputs are not for publication. Review historical source paths before use. No new hardware measurements claimed.
