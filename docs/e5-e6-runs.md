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
ssh babel
git clone https://github.com/vicky0619/synthetic-task-reliability.git ~/synthetic-task-reliability
cd ~/synthetic-task-reliability && git checkout p2
mkdir -p logs
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv is missing
cp .env.example .env && chmod 600 .env               # fill in MODAL_TOKEN_ID, MODAL_TOKEN_SECRET, HF_TOKEN
sacctmgr show assoc user=$USER format=account,qos    # your <account>
```

Download and prepare the tasks on a CPU node (`/data` is only mounted on compute nodes, so the HF cache goes there):

```bash
sbatch --account=<account> --job-name=prep-tasks --export=ALL,HF_HOME=/data/user_data/$USER/str/hf,UV_CACHE_DIR=/data/user_data/$USER/str/uv-cache \
  scripts/babel/run_job.sbatch uv run python scripts/prepare_tasks.py
tail -f logs/prep-tasks-*.out     # wait for "end="
ls data/tasks/nemotron | wc -l    # 300
ls data/tasks/terminalworld | wc -l   # 100
```

Check your home quota (`quota -s` or `du -sh ~/synthetic-task-reliability`). If `data/` is too big,
move it to `/data/user_data/$USER/str/data` and symlink it. Jobs only read it on compute nodes, where
`/data` is mounted.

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

## Step 2: pilot (10 tasks per set, gives the budget estimate)

```bash
for s in tb2 terminalworld nemotron; do
  sbatch $PAIR --job-name=pilot-q8-$s  scripts/babel/run_with_vllm.sbatch Qwen/Qwen3-8B             configs/jobs/${s}__qwen3-8b__pilot.yaml
  sbatch $PAIR --job-name=pilot-nt8-$s scripts/babel/run_with_vllm.sbatch nvidia/Nemotron-Terminal-8B configs/jobs/${s}__nemotron-terminal-8b__pilot.yaml
done
# after they finish:
uv run python scripts/collect_results.py jobs/*__qwen3-8b__pilot jobs/*__nemotron-terminal-8b__pilot --out results/pilot_p2.csv
uv run python analysis/estimate_budget.py results/pilot_p2.csv   # set sandbox_usd_per_hour in configs/run.yaml first
```
Modal rate seen in E7: about $0.13 per sandbox-hour. 1,801 trials at 20–45 min each comes to about **$80–170**.
Cut TB2 trials 3 → 2 before cutting a model (team rule), starting with `qwen3.5-9b`.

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

```bash
# A4: main numbers, then clean tasks only, with per-stratum breakdown
uv run python analysis/a4_inflation.py results/e5_tb2.csv results/e6_*.csv --out results/a4_inflation.csv --by-stratum
uv run python analysis/a4_inflation.py results/e5_tb2.csv results/e6_*.csv --out results/a4_inflation_clean.csv \
  --exclude-flags results/e7_sanity_flags.csv --by-stratum
# A5: needs P1's E4 CSVs (DeepSeek-V3.2 complete on Nemotron) + public TB2
uv run python analysis/a5_self_preference.py results/e4_*.csv results/tb2_public.csv --out results/a5_self_preference.csv
# Data-section tables
uv run python analysis/data_stats.py > docs/data_tables.md
```

## Cancel or clean up

- `scancel <jobid>` (your own job IDs only). vLLM dies with the job.
- A cancelled job resumes when you resubmit the same config. To start over, delete `jobs/<job_name>` first.
