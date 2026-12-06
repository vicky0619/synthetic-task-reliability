# E5 and E6: how to run them (P2)

| Exp | Model(s) | Task set | Tasks × trials | Trials |
| --- | --- | --- | --- | --- |
| E6 | `qwen3-8b`, `nemotron-terminal-8b` | Nemotron | 300 × 1 | 600 |
| E6 | `qwen3-8b`, `nemotron-terminal-8b` | TerminalWorld | 100 × 2 | 400 |
| E5 | `qwen3-8b`, `nemotron-terminal-8b`, `qwen3.5-9b` | TB2 | 89 × 3 | 801 |

All three models are open 8–9B checkpoints, so **inference is free on Babel GPUs**. Only the sandboxes
cost money (Modal). Fireworks isn't needed: it doesn't serve Nemotron-Terminal-8B serverless, and
mixing providers inside the matched pair would break A4.

## Settings (matched pair)

- `qwen3-8b` and `nemotron-terminal-8b` share every setting (`tests/test_p2_scripts.py` checks this):
  context **40,960** (Qwen3-8B's native window, and the eval setting Pi et al. 2026 used for the
  13.0% TB2 number), temperature 0.7 (E1), Terminus-2 defaults, each task's own timeout,
  vLLM `--reasoning-parser qwen3`.
- `qwen3.5-9b`: context 131,072 (same as the other open models), `--reasoning-parser qwen3`.
- Harbor sends no `max_tokens` on chat completions, so a reply can use whatever context is left.
- Sanity target for E5 (Pi et al., Table 3): TB2 ≈ **2.5%** for Qwen3-8B and **13.0%** for Nemotron-Terminal-8B.

## How a Babel run works

`scripts/babel/run_with_vllm.sbatch <hf-id> <job.yaml>` is one GPU job that:
1. starts vLLM on the node (localhost, a free port),
2. points the job config at it (`scripts/set_api_base.py`),
3. runs `harbor run` (sandboxes on Modal, 16 concurrent trials),
4. on preemption: Slurm requeues the job, vLLM comes back on the new node, the saved
   `jobs/<job>/config.json` is re-pointed, and `harbor job resume` continues. Trials killed by a lost
   server (connection-type exceptions) are deleted and rerun.

No SSH tunnel and no laptop involved. **Never run two jobs with the same config at once** (it corrupts the
job directory, see `docs/runnability.md`).

## One-time setup on Babel

```bash
ssh babel     # or an interactive job; sbatch works from compute nodes too
git clone https://github.com/vicky0619/synthetic-task-reliability.git ~/synthetic-task-reliability
cd ~/synthetic-task-reliability && git checkout p2
mkdir -p logs
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv is missing
uv sync
sacctmgr show assoc user=$USER format=account,qos    # your <account>; needs preempt_qos (GPU) and preempt_cpu_qos
```

**Storage.** Home quotas are small, and `jobs/` (trajectories) and `data/` (tasks) grow to several GB. Keep both on `/data`.
`/data` is mounted on compute nodes only, so run this from a compute node:
```bash
mkdir -p /data/user_data/$USER/str/{data,jobs}
ln -sfn /data/user_data/$USER/str/data data && ln -sfn /data/user_data/$USER/str/jobs jobs
```

**Keys (`.env`, `chmod 600`, never commit).** `cp .env.example .env`, then:
- `FIREWORKS_AI_API_KEY`: only for the DeepSeek run (Fireworks dashboard → API Keys; the account needs billing set up
  for on-demand deployments).
- Modal: if `uv run modal token info` already shows your workspace (token in `~/.modal.toml`), **delete the empty
  `MODAL_TOKEN_ID=` / `MODAL_TOKEN_SECRET=` lines** so they don't override it with empty values. Otherwise run
  `uv run modal token new`, or paste a token pair from Modal dashboard → Settings → API Tokens. Check that the workspace
  has credit or billing for about $80–170.
- `HF_TOKEN`: optional (the datasets are public); it avoids rate limits.

Download and prepare the tasks on a CPU node:

```bash
sbatch --account=<account> --job-name=prep-tasks --export=ALL,HF_HOME=/data/user_data/$USER/str/hf,UV_CACHE_DIR=/data/user_data/$USER/str/uv-cache \
  scripts/babel/run_job.sbatch uv run python scripts/prepare_tasks.py
tail -f logs/prep-tasks-*.out     # wait for "end="
ls data/tasks/nemotron | wc -l    # 300
ls data/tasks/terminalworld | wc -l   # 100
```

Partitions: the scripts default to `--partition=preempt` (GPU QoS `preempt_qos`, CPU QoS `preempt_cpu_qos`).
If your group has its own partition (for example `msp` / `msp-cpu`), add `--partition=<p> --qos=<q>` to `sbatch`; it
overrides the script's defaults.

## E4 help: DeepSeek-V3.2 on the remaining Nemotron tasks (for P1)

Fireworks has no serverless DeepSeek-V3.2. `scripts/run_fireworks_deployment.py` rents an 8×H200 deployment
(about $64/h), runs a smoke trial, runs the job, and deletes the deployment. Background: `docs/fireworks-deployment.md`.
Running the client as a Babel CPU job means no laptop can fall asleep and leave the deployment billing.

```bash
cd ~/synthetic-task-reliability
set -a; . ./.env; set +a
uv run python scripts/run_fireworks_deployment.py --cleanup        # key check; no output = OK

# 194 tasks = the 224 left minus the 30 that every analysis drops (tasks/exclude_analysis.txt).
# Use tasks/e4_deepseek_nemotron_rest.txt instead for all 224 (P1's choice).
sbatch --account=<account> --job-name=ds-nemo-rest scripts/babel/run_job.sbatch \
  uv run python scripts/run_fireworks_deployment.py --alias deepseek-v3.2 --task-set nemotron \
    --tasks tasks/e4_deepseek_nemotron_rest_analysed.txt \
    --max-minutes 90 --concurrency 32 --smoke-task easy__data_querying_task_3238
tail -f logs/ds-nemo-rest-*.out
```
Cost cap: 90 min × $64/h = **$96**. When it ends:
1. The log ends with `deployment lived N min` and a `rows, errors, unfinished` line.
2. **Fireworks dashboard → Deployments must be empty.** If not, or if the Slurm job died or was preempted, run
   `--cleanup` again right away.
3. Send `results/nemotron__deepseek-v3.2__full-*.csv` and `.errors.csv` to P1 and commit them. Never commit `jobs/`.
4. Gaps: `uv run python scripts/missing_trials.py tasks/e4_deepseek_nemotron_rest_analysed.txt results/nemotron__deepseek-v3.2__full-<new>.csv --model deepseek-v3.2 --task-set nemotron --trials 1 --out tasks/e4_deepseek_nemotron_rest2.txt`.

Shortcut for Steps 1 and 3: `bash scripts/babel/submit_p2.sh smoke`, then `... check`, then `... full`.

## Step 1: smoke tests (1 task each, about 10–30 min including first weight download)

```bash
cd ~/synthetic-task-reliability
A=<account>
PAIR="--account=$A --gres=gpu:L40S:1 --export=ALL,REASONING_PARSER=qwen3,MAX_MODEL_LEN=40960"

for s in tb2 terminalworld nemotron; do
  sbatch $PAIR --job-name=smoke-q8-$s  scripts/babel/run_with_vllm.sbatch Qwen/Qwen3-8B             configs/jobs/${s}__qwen3-8b__pilot-smoke.yaml
  sbatch $PAIR --job-name=smoke-nt8-$s scripts/babel/run_with_vllm.sbatch nvidia/Nemotron-Terminal-8B configs/jobs/${s}__nemotron-terminal-8b__pilot-smoke.yaml
done
sbatch --account=$A --gres=gpu:L40S:1 --export=ALL,REASONING_PARSER=qwen3,MAX_MODEL_LEN=131072 \
  --job-name=smoke-q35-tb2 scripts/babel/run_with_vllm.sbatch Qwen/Qwen3.5-9B configs/jobs/tb2__qwen3.5-9b__pilot-smoke.yaml
```

Check:
```bash
squeue --me -o "%i %j %T %N %M"
tail -n 30 logs/smoke-nt8-tb2-*.out          # harbor progress
grep -iE "error|traceback" logs/*.vllm.log | head
uv run python scripts/collect_results.py jobs/*__pilot-smoke --out results/smoke_p2.csv
cat results/smoke_p2.csv results/smoke_p2.errors.csv
```
A trial with a reward (0 or 1) and no exception means the setup works. Look at one trajectory
(`jobs/<job>/<trial>/agent/`) for each model: it should run commands. Watch for repeated JSON parse
errors or "exceeded ... tokens" messages.

If `Qwen3.5-9B` fails to load in vLLM 0.33 (multimodal checkpoint), read the `.vllm.log`. Text-only serving
may need `EXTRA_VLLM_ARGS`. Use a file for the args instead of `--export`, because `--export` splits on commas.

## Step 2: budget check during the full run (no separate pilot)

A pilot would repeat about 60 trials (about 3% of the cost) that the full run then runs again, since job names differ.
So we skip it and check the budget from the full run itself:
1. About 1 hour after the full jobs start, collect what has finished (Step 4 commands work on partial jobs) and
   check the Modal dashboard (Usage).
2. `uv run python analysis/estimate_budget.py results/e6_qwen3-8b.csv` (set `sandbox_usd_per_hour: 0.13` in
   `configs/run.yaml` first) projects the total.
3. Too expensive: `scancel` the job. Nothing is lost; resubmitting the same command resumes. To cut TB2 trials 3 → 2,
   cap the analysis with `--max-trials 2` (or regenerate the TB2 configs before they start).

Modal rate seen in E7: about $0.13 per sandbox-hour. 1,801 trials at 20–45 min each comes to about **$80–170**.
Cut TB2 trials 3 → 2 before cutting a model (team rule), starting with `qwen3.5-9b`.
The `__pilot.yaml` configs stay in the repo in case anyone wants a separate pilot.

## Step 3: full runs (pair first: A4 needs it on all three sets)

```bash
# E6 (4 jobs, 4 GPUs, in parallel)
for s in nemotron terminalworld; do
  sbatch $PAIR --job-name=e6-q8-$s  scripts/babel/run_with_vllm.sbatch Qwen/Qwen3-8B             configs/jobs/${s}__qwen3-8b__full.yaml
  sbatch $PAIR --job-name=e6-nt8-$s scripts/babel/run_with_vllm.sbatch nvidia/Nemotron-Terminal-8B configs/jobs/${s}__nemotron-terminal-8b__full.yaml
done
# E5 for the pair
sbatch $PAIR --job-name=e5-q8-tb2  scripts/babel/run_with_vllm.sbatch Qwen/Qwen3-8B             configs/jobs/tb2__qwen3-8b__full.yaml
sbatch $PAIR --job-name=e5-nt8-tb2 scripts/babel/run_with_vllm.sbatch nvidia/Nemotron-Terminal-8B configs/jobs/tb2__nemotron-terminal-8b__full.yaml
# E5 for Qwen3.5-9B
sbatch --account=$A --gres=gpu:L40S:1 --export=ALL,REASONING_PARSER=qwen3,MAX_MODEL_LEN=131072 \
  --job-name=e5-q35-tb2 scripts/babel/run_with_vllm.sbatch Qwen/Qwen3.5-9B configs/jobs/tb2__qwen3.5-9b__full.yaml
```

16 concurrent trials share one L40S. At 40,960 context it holds only a few full-length sequences at a time, so vLLM queues
the rest. If a job is slow (check `logs/*.vllm.log` for running/waiting counts), resubmit it with `--gres=gpu:L40S:2`. It
resumes, and tensor parallelism doubles the KV cache.

If you have no Modal credit left, lower `N_CONCURRENT` (e.g. `--export=ALL,...,N_CONCURRENT=8`). This only affects
fresh runs; resumed runs keep the saved setting.

## Step 4: collect, find gaps, rerun

```bash
uv run python scripts/collect_results.py jobs/{nemotron,terminalworld}__qwen3-8b__full             --out results/e6_qwen3-8b.csv
uv run python scripts/collect_results.py jobs/{nemotron,terminalworld}__nemotron-terminal-8b__full --out results/e6_nemotron-terminal-8b.csv
uv run python scripts/collect_results.py jobs/tb2__qwen3-8b__full jobs/tb2__nemotron-terminal-8b__full jobs/tb2__qwen3.5-9b__full --out results/e5_tb2.csv

# what is still missing (example: Nemotron for qwen3-8b); task-side failures are skipped
uv run python scripts/missing_trials.py tasks/nemotron.txt results/e6_qwen3-8b.csv \
  --model qwen3-8b --task-set nemotron --trials 1 --out tasks/rest_nemotron__qwen3-8b.txt
uv run python scripts/make_job.py --tier full --models qwen3-8b --task-sets nemotron \
  --task-list tasks/rest_nemotron__qwen3-8b.txt --suffix=-rerun1
sbatch $PAIR --job-name=e6-q8-nemo-rerun1 scripts/babel/run_with_vllm.sbatch Qwen/Qwen3-8B configs/jobs/nemotron__qwen3-8b__full-rerun1.yaml
uv run python scripts/collect_results.py jobs/nemotron__qwen3-8b__full-rerun1 --out results/e6_qwen3-8b.rerun1.csv
```
List the rerun CSVs after the originals when running the analysis. Trials are renumbered across files.

## Step 5: analysis

Analysis convention (P3's E7 recommendations): always drop `tasks/exclude_analysis.txt` (56 tasks). Drop
`tasks/tb2_unstable.txt` (11 TB2 tasks broken since the public runs) whenever our TB2 runs meet public ones.

```bash
EX="--exclude tasks/exclude_analysis.txt"
P2="results/e5_tb2.csv results/e5_tb2.rerun2.csv results/e6_*.csv"   # originals first, then reruns
# A4: main (all 89 TB2 tasks) and the 78-stable-task check
uv run python analysis/a4_inflation.py $P2 $EX --max-trials 3 --by-stratum --label main \
  --out results/a4_inflation.csv
uv run python analysis/a4_inflation.py $P2 $EX --exclude tasks/tb2_unstable.txt --max-trials 3 \
  --label tb2_stable --out results/a4_inflation_tb2stable.csv
# A5: e4_*.csv already holds every E4 model (DeepSeek's Nemotron runs are merged into e4_deepseek-v3.2.csv;
# do not also pass nemotron__deepseek-v3.2__*.csv, or its trials count twice)
uv run python analysis/a5_self_preference.py results/e4_*.csv $P2 results/tb2_public.csv \
  $EX --exclude tasks/tb2_unstable.txt --max-trials 3 --out results/a5_self_preference.csv
# Figures (figures/a4_*.png, figures/a5_*.png) and report tables (results/a4_a5_tables.md)
uv run python analysis/a4_a5_plots.py
# Data-section tables
uv run python analysis/data_stats.py > docs/data_tables.md
```
`--max-trials 3` puts public TB2 (5 trials per task) on the same budget as our runs. Results and how to read
them: `results/a4_a5_findings.md`.
List every result file once. Pilot and smoke CSVs would count as extra trials.

## Cancel or clean up

- `scancel <jobid>` (your own job IDs only). vLLM dies with the job.
- A cancelled job resumes when you resubmit the same config. To start over, delete `jobs/<job_name>` first.
