#!/usr/bin/env bash
# Shared isolated environment for the new matched V5/V6 runs.
# No changes to the installed DTK libraries or old V5 launcher.
for key in ${!SENSENOVA_@}; do unset "$key"; done
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY=127.0.0.1,localhost,::1 no_proxy=127.0.0.1,localhost,::1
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
export SENSENOVA_FUSED_ROUTER_LINEAR=1
export SENSENOVA_V3_BMM_DEBUG=0
export SENSENOVA_V4_ROUTER_DEBUG=0
export SENSENOVA_V5_ROUTER_NORM=1
export SENSENOVA_V5_ROUTER_NORM_DEBUG=0

export SENSENOVA_V6_MHC_MERGE=1
export SENSENOVA_V6_MHC_MERGE_DEBUG=0
ulimit -c 0

export SENSENOVA_V7_MHC_FRONT=0
export SENSENOVA_V7_MHC_FRONT_DEBUG=0
