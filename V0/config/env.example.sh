# Copy to env.local.sh if desired, then edit. Or export these variables in your shell.
# This file is sourced as shell code; only use trusted local configuration.
export MODEL_PATH="${MODEL_PATH:-/path/to/SenseNova-Loop-9B}"
# export SGLANG_PYTHON_PATH="/path/to/another/verified/V0/python"
# export RUN_DIR="/path/to/output"
# export DTK_ENV="/opt/dtk/env.sh"
export GPU_ID="${GPU_ID:-0}"
export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-30000}"
export GRAPH_MODE="${GRAPH_MODE:-off}"
export CONTEXT_LENGTH="${CONTEXT_LENGTH:-2048}"
export MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-64}"
export RANDOM_SEED="${RANDOM_SEED:-20261127}"
