# P2 handover: E4 (DeepSeek), E5, E6 status and how to help finish

Status as of 2026-11-17. Owner: P2. Branch: `p2`.

## Where things stand

All full runs are finished: **1,632 of 2,025 planned trials** have a reward. The rest stopped mostly
because the Modal workspace hit its spend limit around 14:00 on 2026-11-17 (`ResourceExhaustedError`).
**333 trials are left**; everything needed to run them is committed (task lists, job configs, one command).

| Exp | Model | Task set | Planned | Done | Pass rate | Left to rerun |
| --- | --- | --- | --- | --- | --- | --- |
| E4 (for P1) | deepseek-v3.2 | Nemotron (rest) | 224 | 207 | 35.7% | 0 (17 errors are task-side) |
| E6 | qwen3-8b | Nemotron | 300 | 259 | 7.3% | 27 |
| E6 | qwen3-8b | TerminalWorld | 200 | 181 | 13.3% | 9 |
| E6 | nemotron-terminal-8b | Nemotron | 300 | 236 | 36.4% | 55 |
| E6 | nemotron-terminal-8b | TerminalWorld | 200 | 156 | 24.4% | 34 |
| E5 | qwen3-8b | TB2 | 267 | 187 | 2.1% (paper 2.5%) | 80 |
| E5 | nemotron-terminal-8b | TB2 | 267 | 266 | 9.8% (paper 13.0%) | 1 |
| E5 | qwen3.5-9b | TB2 | 267 | 140 | 22.1% | 127 |

Pass rates are over trials done so far, before any exclusion list; treat them as provisional until the
reruns are in. "Left to rerun" leaves out tasks whose errors say the task itself is broken
(`ImageBuildError`, `RewardFileNotFoundError`, `EnvironmentStartTimeoutError`): a rerun fails the same way.

### Result files (committed)

| File | Contents |
| --- | --- |
| `results/nemotron__deepseek-v3.2__full-1794896883.csv` (+ `.errors.csv`) | E4 DeepSeek-V3.2 on `tasks/e4_deepseek_nemotron_rest.txt`, for P1 |
| `results/e6_qwen3-8b.csv`, `results/e6_nemotron-terminal-8b.csv` (+ `.errors.csv`) | E6, Nemotron + TerminalWorld |
| `results/e5_tb2.csv` (+ `.errors.csv`) | E5, all three models on TB2 |
| `results/smoke_p2.csv` | E5/E6 smoke tests (1 task each) |

Columns: `model, task_set, task_id, trial, pass, tokens_in, tokens_out, wall_time, cost`. Errors files list
trials with no reward and their exception type.

### Cost so far

- **Modal: $289** (sandboxes for every run, including E4). The plan estimated $80–170. Effective rate:
  about **$0.72 per trial-hour** of agent wall time (includes image builds and errored trials).
- **Fireworks: about $93** (DeepSeek-V3.2 deployment, 87 min at about $64/h). Deployment deleted; nothing left running.
- Babel GPUs (vLLM for the 8–9B models) are free.

## What is left: 13 rerun jobs, 333 trials, about $62 Modal

A rerun job runs the same trial count for every task, so the gaps are split by how many trials each task
still needs: `tasks/rerun1/<set>__<model>.need<N>.txt` → `configs/jobs/<set>__<model>__full-rerun1-n<N>.yaml`
(N trials per task). This runs exactly the missing 333 trials, not 651.

Pick a **bundle**, claim it in the group chat, then run it. Bundles are independent.

| Bundle | `FILTER` | Jobs | Trials | Est. Modal | Priority |
| --- | --- | --- | --- | --- | --- |
| E6 Nemotron | `nemotron__` | q8 n1, nt8 n1 | 82 | ~$10 | high (E6) |
| E6 TerminalWorld | `terminalworld__` | q8 n1/n2, nt8 n1/n2 | 43 | ~$8 | high (E6) |
| E5 TB2 pair | `tb2__qwen3-8b` and `tb2__nemotron` | q8 n1/n2/n3, nt8 n1 | 81 | ~$16 | high (E5 pair, A4) |
| E5 TB2 Qwen3.5-9B | `qwen3.5-9b` | q35 n1/n2/n3 | 127 | ~$29 | low: the plan's budget fallback drops this model first |

Estimates use each run's mean trial time so far (9–28 min) × $0.72/h; TB2 trials are the long ones.

## How to run a bundle

You need a Babel account and a Modal workspace with credit (each person pays for their own bundle).

1. **One-time setup** (repo, `uv sync`, `data/` and `jobs/` symlinks on `/data`, `.env`, task download):
   follow "One-time setup on Babel" in `docs/e5-e6-runs.md`. Check `uv run modal token info` shows your
   workspace. You only need the task sets of your bundle prepared (TB2 is downloaded by Harbor itself).
2. **Get the branch:** `git fetch && git checkout p2 && git pull`.
3. **Submit** from the repo root (add `SBATCH_EXTRA="--account=<acct>"` if your default account differs):
   ```bash
   bash scripts/babel/submit_p2.sh rerun nemotron__          # FILTER from the table
   ```
   One L40S job per config, named `r1-<model>-<set>-n<N>`. First run downloads model weights (about 10 min).
   Preemption is handled: Slurm requeues the job and it resumes where it stopped.
4. **Watch:**
   ```bash
   squeue --me -o "%i %j %T %M %N"
   tail -n 20 logs/r1-*.out
   grep -l "spend limit" logs/r1-*.out     # Modal ran out: top up, then resubmit the same command (it resumes)
   ```
5. **Collect and commit** once `squeue` shows none of your `r1-*` jobs:
   ```bash
   bash scripts/babel/submit_p2.sh collect     # writes results/e6_<model>.rerun1.csv, results/e5_tb2.rerun1.csv
   git add results/*.rerun1*.csv && git commit -m "results: rerun1 <bundle>" && git push
   ```
   If two people collect different bundles of the same file (for example both E6 bundles), the second one
   should `git pull` first and commit theirs under a different name, e.g. `results/e6_qwen3-8b.rerun1-tw.csv`.
   **Never commit `jobs/` or `.env`.**

### Running a bundle on Sail instead of Modal

Harbor also supports Sail (`harbor[sail]` is installed). Put `SAIL_API_KEY` in `.env`, then:
```bash
bash scripts/babel/submit_p2.sh sail-check          # free check: oracle solves 1 TB2 task on Sail (no GPU, minutes)
bash scripts/babel/submit_p2.sh smoke-sail          # 1 TB2 task with qwen3.5-9b via vLLM, sandbox on Sail
HARBOR_ENV=sail bash scripts/babel/submit_p2.sh rerun qwen3.5-9b
```
`HARBOR_ENV` applies to fresh runs; a resumed job keeps the provider it started with. Mixing providers can change
results (Modal blocks some things a Sail VM allows; see `docs/e7-sanity.md`), so prefer Sail for the Qwen3.5-9B
bundle (not part of the matched pair) and say in the report which trials ran where. The provider of each job is in
`jobs/<job>/config.json` (`environment.type`).

Rules: never submit a bundle someone else has claimed (two jobs with the same job name corrupt results only
on the same filesystem, but double runs waste money). Don't edit the rerun configs; regenerate them instead
(see below).

## For the analysis

- List the rerun CSVs after the originals; `analysis/load_results.py` renumbers trials across files.
- Always drop `tasks/exclude_analysis.txt`; on TB2 also report the 78 stable tasks (`tasks/tb2_unstable.txt`).
- If Qwen3.5-9B is not rerun, it has 140 trials covering all 89 TB2 tasks unevenly; report it as partial.

## Regenerating the rerun lists (after a rerun round)

```bash
uv run python scripts/missing_trials.py tasks/tb2.txt results/e5_tb2.csv \
  --model qwen3-8b --task-set tb2 --trials 3 --out tasks/rerun2/tb2__qwen3-8b.txt --by-need
uv run python scripts/make_job.py --tier full --models qwen3-8b --task-sets tb2 \
  --task-list tasks/rerun2/tb2__qwen3-8b.need1.txt --attempts 1 --suffix=-rerun2-n1
```
`missing_trials.py` reads a single CSV; concatenate the original and rerun CSVs first (same header) when
computing a second round. `submit_p2.sh rerun` only picks up `-rerun1-` configs; change the glob for round 2.

## Known issues fixed on this branch

- Resume after preemption failed with "already has a lock.json that does not match": vLLM comes back on a
  new port. `scripts/set_api_base.py` now rewrites the job config, every trial config and `lock.json`.
- vLLM venv install race between parallel jobs (now under a lock); LiteLLM needs a placeholder
  `OPENAI_API_KEY` for local vLLM.
