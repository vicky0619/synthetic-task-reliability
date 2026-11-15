#!/bin/bash
# Run a long client-side job (harbor run, run_fireworks_deployment.py) on a Babel CPU node, so a
# laptop going to sleep cannot stall it. The node only runs the Harbor client; sandboxes stay on Modal
# and inference on Fireworks/Babel servers.
#
#   sbatch --job-name=<name> scripts/babel/run_job.sbatch <command ...>
#   e.g. sbatch --job-name=ds-nemo scripts/babel/run_job.sbatch \
#          uv run python scripts/run_fireworks_deployment.py --alias deepseek-v3.2 --task-set nemotron --max-minutes 120
#
# Keys come from .env in the repo root (chmod 600). Not requeued: a preempted run must not silently
# start a second deployment; the deployment scales to zero by itself after 5 idle minutes.
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=preempt
#SBATCH --qos=preempt_cpu_qos
#SBATCH --no-requeue
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set -a; . ./.env; set +a
echo "host=$(hostname) start=$(date -Is) cmd=$*"
"$@"
echo "end=$(date -Is)"
