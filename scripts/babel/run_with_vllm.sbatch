#!/bin/bash
# Serve a model with vLLM AND run its Harbor job on the same Babel GPU node (free GPUs, no SSH tunnel).
# Sandboxes run on the job's environment (Modal by default; HARBOR_ENV=sail switches a fresh run to Sail);
# only the model and the Harbor client live on Babel.
#
#   sbatch --account=<account> --job-name=<name> --gres=gpu:L40S:1 \
#     --export=ALL,REASONING_PARSER=qwen3,MAX_MODEL_LEN=40960 \
#     scripts/babel/run_with_vllm.sbatch <hf-id> <configs/jobs/....yaml>
#
# Submit from the repo root (it holds .env, data/tasks/ and jobs/; `mkdir -p logs` first).
# Preemption-safe: the job is requeued, vLLM comes back on whatever node/port it gets, the job's
# saved config.json is re-pointed at it, and `harbor job resume` continues where it stopped.
# Trials that died from a lost server (RESUME_FILTER exception types) are removed and rerun.
# Optional env: REASONING_PARSER, MAX_MODEL_LEN (default 40960), EXTRA_VLLM_ARGS,
#   N_CONCURRENT (overrides the job's n_concurrent_trials), RESUME_FILTER,
#   HARBOR_ENV (sandbox provider for a fresh run, e.g. sail; a resume keeps the saved one).
#SBATCH --output=logs/%x-%j.out
#SBATCH --requeue
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -euo pipefail

HF_ID="${1:?usage: run_with_vllm.sbatch <hf-id> <job.yaml>}"
JOB_YAML="${2:?usage: run_with_vllm.sbatch <hf-id> <job.yaml>}"
VLLM_VERSION="0.33.0"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-40960}"
RESUME_FILTER="${RESUME_FILTER:-APIConnectionError InternalServerError ServiceUnavailableError BadGatewayError APIError Timeout}"

cd "$SLURM_SUBMIT_DIR"
set -a; . ./.env; set +a
# LiteLLM's openai/ provider refuses to send a request without an API key, even to a local server.
# Our vLLM runs without --api-key and accepts any value, so a placeholder is enough.
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"

# Weights, venvs and caches go to /data/user_data (home quota is small; same layout as serve_model.sbatch).
BASE="/data/user_data/${USER}/str"
export HF_HOME="${BASE}/hf" UV_CACHE_DIR="${BASE}/uv-cache" VLLM_CACHE_ROOT="${BASE}/vllm-cache"
VENV="${BASE}/venv-vllm-${VLLM_VERSION}"
mkdir -p "$HF_HOME" "$UV_CACHE_DIR" "$VLLM_CACHE_ROOT" logs
# Several jobs can start at once and share this venv: install under a lock so only one builds it.
(
  flock 9
  if [ ! -x "${VENV}/bin/vllm" ]; then
    uv venv --allow-existing --python 3.12 "$VENV"
    uv pip install --python "${VENV}/bin/python" "vllm==${VLLM_VERSION}"
  fi
  uv pip install --python "${VENV}/bin/python" ninja
) 9>"${BASE}/.venv-vllm-${VLLM_VERSION}.lock"
TP="${SLURM_GPUS_ON_NODE:?submit with --gres=gpu:L40S:<n>}"

PORT=$((8100 + RANDOM % 800))
while ss -ltn | awk '{print $4}' | grep -q ":${PORT}$"; do PORT=$((PORT + 1)); done
URL="http://localhost:${PORT}/v1"
echo "host=$(hostname) start=$(date -Is) restart=${SLURM_RESTART_COUNT:-0} model=${HF_ID} port=${PORT} max_model_len=${MAX_MODEL_LEN} job=${JOB_YAML}"

ARGS=(--served-model-name "$HF_ID" --max-model-len "$MAX_MODEL_LEN" --port "$PORT"
      --host 127.0.0.1 --tensor-parallel-size "$TP")
[ -n "${REASONING_PARSER:-}" ] && ARGS+=(--reasoning-parser "$REASONING_PARSER")
# shellcheck disable=SC2086
PATH="${VENV}/bin:${PATH}" "${VENV}/bin/vllm" serve "$HF_ID" "${ARGS[@]}" ${EXTRA_VLLM_ARGS:-} \
  > "logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

for _ in $(seq 1 240); do   # up to 40 min (first run downloads weights and compiles)
  if curl -sf "${URL}/models" > /dev/null; then break; fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then echo "vLLM exited; see the .vllm.log"; exit 1; fi
  sleep 10
done
curl -sf "${URL}/models" > /dev/null || { echo "vLLM not ready after 40 min"; exit 1; }
echo "vllm ready $(date -Is)"

JOB_NAME=$(uv run python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['job_name'])" "$JOB_YAML")
EXTRA=()
[ -n "${N_CONCURRENT:-}" ] && EXTRA+=(-n "$N_CONCURRENT")
[ -n "${HARBOR_ENV:-}" ] && EXTRA+=(-e "$HARBOR_ENV")
if [ -f "jobs/${JOB_NAME}/config.json" ]; then
  echo "resuming jobs/${JOB_NAME}"
  uv run python scripts/set_api_base.py --job-dir "jobs/${JOB_NAME}" "$URL"
  FILTERS=(); for e in $RESUME_FILTER; do FILTERS+=(-f "$e"); done
  uv run harbor job resume -p "jobs/${JOB_NAME}" "${FILTERS[@]}"
else
  LOCAL_CFG="logs/${JOB_NAME}.${SLURM_JOB_ID}.yaml"
  uv run python scripts/set_api_base.py "$JOB_YAML" "$URL" --out "$LOCAL_CFG"
  uv run harbor run -c "$LOCAL_CFG" --env-file .env -y -q "${EXTRA[@]}"
fi
echo "end=$(date -Is)"
