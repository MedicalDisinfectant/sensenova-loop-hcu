# V4 — Fused RMS + Router Linear

V4 preserves V1 Sinkhorn, V2 two-stream BMM and V3 Router Linear. It fuses RMS and the 8192-to-8 projection using FP32 reductions, epsilon 1e-6, BK 2048 for BF16 M=1 and 1024 otherwise, four warps. It computes dot(x,W)*inv_rms+b, not dot(x*inv_rms,W)+b; numerical equivalence is not bitwise guaranteed. Unsupported cases fall back to V3.

## Run on HCU (Linux)
From V4, configure MODEL_PATH and V0_DIR if needed, then:
```bash
bash environment/check_env.sh
bash scripts/restore.sh
bash scripts/verify_v4_router_rms.sh
bash scripts/start_v4.sh
bash scripts/wait_ready.sh
bash scripts/smoke_test.sh
bash scripts/bench_6cases.sh
bash scripts/stop_v4.sh
```
For matched A/B, restore sibling V2 and V3 first with their release scripts. Start only one service at a time using scripts/start_v3_ab.sh or scripts/start_v4.sh. Run `bash benchmark/run_v4_profling.sh bench v3` (or v4); modes regress and profile are also available. Stop using the matching stop script. Run `bash benchmark/collect_ab.sh` after both versions. Historical A/B uses the V2 benchmark client, 128 input / 64 output, concurrency 1, three rounds, seed 20261127. Results are local.

Historical kernel naming V5-B is intentional. The release launcher enables SENSENOVA_V5_ROUTER_NORM=1 for V4 only. Hardware validation is required before claiming accuracy or speed improvements.
