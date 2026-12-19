#!/usr/bin/env bash
# Shared isolated environment for the new matched V2/V3 runs.
# No changes to the installed DTK libraries or old V2 launcher.
unset ROCBLAS_TENSILE_LIBPATH ROCBLAS_LAYER ROCBLAS_LOG_BENCH_PATH ROCBLAS_LOG_TRACE_PATH ROCBLAS_LOG_PROFILE_PATH
unset SENSENOVA_DEBUG_BYPASS_MHC
case "${LD_LIBRARY_PATH:-}:${LD_PRELOAD:-}" in
  *auto_select_test*|*optimization_configs*|*library_gpu5*|*mhc_fused_v*|*rocblas_tuned*)
    echo "STOP: suspected tuned library in LD environment" >&2; exit 1;;
esac
export HIP_VISIBLE_DEVICES=0
export SGLANG_KV_LAYOUT_HCU_FA=0
export SGLANG_USE_HND_KVCACHE=0
export SENSENOVA_FUSED_SINKHORN=1
export SENSENOVA_FUSED_BMM=1
export SENSENOVA_FUSED_ROUTER_LINEAR=0
export SENSENOVA_V3_BMM_DEBUG=0
export SENSENOVA_V4_ROUTER_DEBUG=0
