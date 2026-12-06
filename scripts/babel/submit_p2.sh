#!/bin/bash
# Submit P2's E5/E6 Babel jobs (vLLM on a free L40S + Harbor, sandboxes on Modal, or Sail with HARBOR_ENV=sail).
#   bash scripts/babel/submit_p2.sh smoke     # 7 jobs, 1 task each (run first)
#   bash scripts/babel/submit_p2.sh full      # 7 full jobs (E6 pair, E5 pair, E5 qwen3.5-9b)
#   bash scripts/babel/submit_p2.sh check     # collect and print the smoke results
#   uv run python scripts/make_rerun.py rerun2         # plan a rerun round from the Modal results (see that file)
#   ROUND=rerun2 bash scripts/babel/submit_p2.sh rerun [FILTER]  # submit configs/jobs/*__full-<ROUND>-n*.yaml;
#                                             # FILTER keeps job names containing it, e.g. qwen3.5-9b or tb2__qwen3-8b
#   EXCLUDE=qwen3.5-9b ROUND=rerun2 bash scripts/babel/submit_p2.sh rerun  # skip job names containing EXCLUDE
#   bash scripts/babel/submit_p2.sh spend         # Modal spend so far for the active workspace (honours MODAL_PROFILE)
#   ROUND=rerun2 bash scripts/babel/submit_p2.sh collect  # results/{e5_tb2,e6_<model>}.<ROUND>.csv, Modal jobs only
#   MODAL_PROFILE=<profile> ...                # bill Modal sandboxes to another workspace (modal token new --profile)
#   bash scripts/babel/submit_p2.sh sail-check  # no GPU, no LLM: oracle solves 1 TB2 task on Sail (key + sandbox work)
#   bash scripts/babel/submit_p2.sh smoke-sail  # 1 TB2 task, qwen3.5-9b, sandbox on Sail (needs SAIL_API_KEY in .env)
#   HARBOR_ENV=sail bash scripts/babel/submit_p2.sh rerun qwen3.5-9b   # run a rerun bundle on Sail
# Run from the repo root. Extra sbatch flags can go in SBATCH_EXTRA, e.g.
#   SBATCH_EXTRA="--account=<acct>" bash scripts/babel/submit_p2.sh full
# Resubmitting a full job resumes it (see run_with_vllm.sbatch); never submit the same job twice at once.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
MODE="${1:?usage: submit_p2.sh smoke|smoke-sail|sail-check|full|check|rerun|spend|collect}"
RUN=scripts/babel/run_with_vllm.sbatch
PAIR_ENV="--export=ALL,REASONING_PARSER=qwen3,MAX_MODEL_LEN=40960"
Q35_ENV="--export=ALL,REASONING_PARSER=qwen3,MAX_MODEL_LEN=131072"
ROUND="${ROUND:-rerun2}"
PROVIDER="${HARBOR_ENV:-modal}"   # sandbox provider for fresh runs (run_with_vllm.sbatch reads HARBOR_ENV)

submit() {  # <job-name> <export> <hf-id> <config>
  local name=$1 env=$2 model=$3 cfg=$4
  [ -f "$cfg" ] || { echo "missing $cfg" >&2; exit 1; }
  # A job folder that exists is resumed with the provider it was saved with; never mix providers that way.
  local saved
  saved=$(python3 -c 'import json,sys
try: print(json.load(open(sys.argv[1]))["environment"]["type"])
except Exception: print("")' "jobs/$(basename "$cfg" .yaml)/config.json")
  if [ -n "$saved" ] && [ "$saved" != "$PROVIDER" ]; then
    echo "skip $name: jobs/$(basename "$cfg" .yaml) already ran on $saved, not $PROVIDER (plan a new round)" >&2; return
  fi
  if squeue --me -h -t PENDING,RUNNING,CONFIGURING,SUSPENDED,REQUEUED -o "%j" | grep -qx "$name"; then
    echo "skip $name: already queued or running"; return
  fi
  # shellcheck disable=SC2086
  echo "$name: $(sbatch --parsable --gres=gpu:L40S:1 $env ${SBATCH_EXTRA:-} --job-name="$name" "$RUN" "$model" "$cfg")"
}

case "$MODE" in
  smoke)
    for s in tb2 terminalworld nemotron; do
      submit "smoke-q8-$s"  "$PAIR_ENV" Qwen/Qwen3-8B               "configs/jobs/${s}__qwen3-8b__pilot-smoke.yaml"
      submit "smoke-nt8-$s" "$PAIR_ENV" nvidia/Nemotron-Terminal-8B "configs/jobs/${s}__nemotron-terminal-8b__pilot-smoke.yaml"
    done
    submit smoke-q35-tb2 "$Q35_ENV" Qwen/Qwen3.5-9B configs/jobs/tb2__qwen3.5-9b__pilot-smoke.yaml
    ;;
  full)
    for s in nemotron terminalworld; do
      submit "e6-q8-$s"  "$PAIR_ENV" Qwen/Qwen3-8B               "configs/jobs/${s}__qwen3-8b__full.yaml"
      submit "e6-nt8-$s" "$PAIR_ENV" nvidia/Nemotron-Terminal-8B "configs/jobs/${s}__nemotron-terminal-8b__full.yaml"
    done
    submit e5-q8-tb2  "$PAIR_ENV" Qwen/Qwen3-8B               configs/jobs/tb2__qwen3-8b__full.yaml
    submit e5-nt8-tb2 "$PAIR_ENV" nvidia/Nemotron-Terminal-8B configs/jobs/tb2__nemotron-terminal-8b__full.yaml
    submit e5-q35-tb2 "$Q35_ENV"  Qwen/Qwen3.5-9B             configs/jobs/tb2__qwen3.5-9b__full.yaml
    ;;
  check)
    uv run python scripts/collect_results.py jobs/*__pilot-smoke --out results/smoke_p2.csv
    column -s, -t results/smoke_p2.csv; echo; column -s, -t results/smoke_p2.errors.csv
    ;;
  sail-check)
    uv run harbor run -d terminal-bench@2.0 --include-task-name cancel-async-tasks -a oracle -e sail \
      --job-name "sail-oracle-check-$(date +%s)" --env-file .env -y -q
    exit
    ;;
  smoke-sail)
    HARBOR_ENV=sail PROVIDER=sail submit smoke-sail-q35-tb2 "$Q35_ENV" Qwen/Qwen3.5-9B configs/jobs/tb2__qwen3.5-9b__pilot-smoke-sail.yaml
    ;;
  rerun)
    shopt -s nullglob
    cfgs=(configs/jobs/*__full-"${ROUND}"-n*.yaml)
    [ ${#cfgs[@]} -gt 0 ] || { echo "no configs for $ROUND; run: uv run python scripts/make_rerun.py $ROUND" >&2; exit 1; }
    if [ "$PROVIDER" = modal ]; then
      echo "Modal profile: $(uv run modal profile current 2>/dev/null) (MODAL_PROFILE=${MODAL_PROFILE:-<default>})"
    fi
    for cfg in "${cfgs[@]}"; do
      job=$(basename "$cfg" .yaml)                  # <set>__<alias>__full-<ROUND>-n<N>
      [[ "$job" == *"${2:-}"* ]] || continue
      [ -n "${EXCLUDE:-}" ] && [[ "$job" == *"$EXCLUDE"* ]] && continue
      set=${job%%__*}; alias=${job#*__}; alias=${alias%%__*}; n=${job##*-}
      case "$alias" in
        qwen3-8b)             hf=Qwen/Qwen3-8B;               env=$PAIR_ENV ;;
        nemotron-terminal-8b) hf=nvidia/Nemotron-Terminal-8B; env=$PAIR_ENV ;;
        qwen3.5-9b)           hf=Qwen/Qwen3.5-9B;             env=$Q35_ENV ;;
        *) echo "skip $job: unknown model $alias" >&2; continue ;;
      esac
      short=$(echo "$alias" | sed 's/nemotron-terminal-8b/nt8/;s/qwen3.5-9b/q35/;s/qwen3-8b/q8/')
      submit "${ROUND/rerun/r}-${short}-${set}-${n}" "$env" "$hf" "$cfg"
    done
    ;;
  spend)
    echo "Modal profile: $(uv run modal profile current 2>/dev/null) (MODAL_PROFILE=${MODAL_PROFILE:-<default>})"
    uv run modal billing summary
    exit
    ;;
  collect)
    shopt -s nullglob
    for m in qwen3-8b nemotron-terminal-8b; do
      d=(jobs/{nemotron,terminalworld}__${m}__full-"${ROUND}"-n*)
      [ ${#d[@]} -gt 0 ] && uv run python scripts/collect_results.py "${d[@]}" --environment modal \
        --out "results/e6_${m}.${ROUND}.csv"
    done
    d=(jobs/tb2__*__full-"${ROUND}"-n*)
    [ ${#d[@]} -gt 0 ] && uv run python scripts/collect_results.py "${d[@]}" --environment modal \
      --out "results/e5_tb2.${ROUND}.csv"
    ;;
  *) echo "usage: submit_p2.sh smoke|smoke-sail|sail-check|full|check|rerun|spend|collect" >&2; exit 1 ;;
esac
squeue --me -o "%i %j %T %M %N"
