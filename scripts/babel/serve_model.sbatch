#!/bin/bash
# Serve one open-source model with vLLM's OpenAI-compatible server.
# Usage: sbatch --gres=gpu:L40S:<n> serve_model.sbatch <hf-id> <port>
#   <n> is also used as --tensor-parallel-size (read from SLURM_GPUS_ON_NODE).
# Optional env: REASONING_PARSER (e.g. qwen3), MAX_MODEL_LEN (default 32768),
#   EXTRA_VLLM_ARGS (pass with --export=ALL,VAR=...).
# Run sbatch from a directory that contains a logs/ subdirectory (mkdir -p logs): the
# --output path below is relative to the submit directory and Slurm does not create it.
#SBATCH --job-name=serve
#SBATCH --output=logs/%x-%j.out
#SBATCH --requeue
# Pass your own Slurm account on the command line: sbatch --account=<your-account> ...
# (find it with: sacctmgr show assoc user=$USER). The preempt partition is used because
# 'general' admits only QoS 'normal'; preempt jobs may be killed with a 2 min grace.
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -euo pipefail

HF_ID="${1:?usage: serve_model.sbatch <hf-id> <port>}"
PORT="${2:?usage: serve_model.sbatch <hf-id> <port>}"
TP="${SLURM_GPUS_ON_NODE:?SLURM_GPUS_ON_NODE is unset; submit with --gres=gpu:L40S:<n>}"
VLLM_VERSION="0.33.0"

# Home is nearly full on Babel, so weights, venv and caches go to /data/user_data.
BASE="/data/user_data/${USER}/str"
export HF_HOME="${BASE}/hf"
export UV_CACHE_DIR="${BASE}/uv-cache"
export VLLM_CACHE_ROOT="${BASE}/vllm-cache"
VENV="${BASE}/venv-vllm-${VLLM_VERSION}"
mkdir -p "$HF_HOME" "$UV_CACHE_DIR" "$VLLM_CACHE_ROOT"

echo "node=$(hostname) model=${HF_ID} port=${PORT} tp=${TP} vllm=${VLLM_VERSION} max_model_len=${MAX_MODEL_LEN:-32768}"
nvidia-smi --query-gpu=name,memory.total --format=csv

if [ ! -x "${VENV}/bin/vllm" ]; then
  uv venv --python 3.12 "$VENV"
  uv pip install --python "${VENV}/bin/python" "vllm==${VLLM_VERSION}"
fi
# vLLM's torch.compile step shells out to ninja, so it must be on PATH.
uv pip install --python "${VENV}/bin/python" ninja
export PATH="${VENV}/bin:${PATH}"

# Compute nodes are shared, so the requested port may be taken. Use the next free one.
while ss -ltn | awk '{print $4}' | grep -q ":${PORT}$"; do PORT=$((PORT + 1)); done
echo "SERVING_PORT=${PORT}"

ARGS=(--served-model-name "$HF_ID" --max-model-len "${MAX_MODEL_LEN:-32768}" --port "$PORT"
      --host 0.0.0.0 --tensor-parallel-size "$TP")
if [ -n "${REASONING_PARSER:-}" ]; then
  ARGS+=(--reasoning-parser "$REASONING_PARSER")
fi

# shellcheck disable=SC2086
exec "${VENV}/bin/vllm" serve "$HF_ID" "${ARGS[@]}" ${EXTRA_VLLM_ARGS:-}
