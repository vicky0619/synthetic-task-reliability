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

## What is left: 13 rerun jobs, 333 trials, about $62 Modal (round `rerun2`)

**All results are Modal-only.** A 2026-11-17 attempt (`rerun1`) ran the gaps on Sail, but Sail can't build
non-Debian images (8 TerminalWorld tasks on CentOS/Rocky/Tarantool) or the TB2 `qemu-*` images, so providers
are not interchangeable. `rerun1` results are not used; `jobs/*rerun1*` stay on disk only as a record.

A rerun job runs the same trial count for every task, so `scripts/make_rerun.py` splits the gaps by how many
trials each task still needs: `tasks/rerun2/<set>__<model>.need<N>.txt` → `configs/jobs/<set>__<model>__full-rerun2-n<N>.yaml`.
It counts only the Modal results CSVs, so it reruns exactly the 333 missing trials.

| Bundle | `FILTER` | Trials | Est. Modal |
| --- | --- | --- | --- |
| E6 Nemotron | `nemotron__` | 82 | ~$10 |
| E6 TerminalWorld | `terminalworld__` | 43 | ~$8 |
| E5 TB2 pair | `tb2__qwen3-8b` and `tb2__nemotron` | 81 | ~$16 |
| E5 TB2 Qwen3.5-9B | `qwen3.5-9b` | 127 | ~$29 |

Estimates: each run's mean trial time so far (9–28 min) × $0.72 per trial-hour (our Modal rate, builds included).

## How to run a round

You need a Babel account and a Modal workspace with credit. One-time setup: "One-time setup on Babel" in
`docs/e5-e6-runs.md`. To bill someone else's Modal workspace, get invited to it, then
`uv run modal token new --profile <name>` and prefix commands with `MODAL_PROFILE=<name>`.

Run it in two phases, so the gaps that matter most get credit first:
```bash
git pull
# Phase 1: E6 + E5 pair gaps (206 trials, ~$33)
MODAL_PROFILE=<name> EXCLUDE=qwen3.5-9b ROUND=rerun2 bash scripts/babel/submit_p2.sh rerun
squeue --me -o "%i %j %T %M %N"; tail -n 20 logs/r2-*.out
MODAL_PROFILE=<name> bash scripts/babel/submit_p2.sh spend          # spend so far in that workspace
# Phase 2, only if ~$30 of credit is left: Qwen3.5-9B (127 trials)
MODAL_PROFILE=<name> ROUND=rerun2 bash scripts/babel/submit_p2.sh rerun qwen3.5-9b
# Collect (any time; rerun when more jobs finish) and commit
ROUND=rerun2 bash scripts/babel/submit_p2.sh collect     # results/e6_<model>.rerun2.csv, results/e5_tb2.rerun2.csv
git add results/*.rerun2*.csv && git commit -m "results: rerun2" && git push
```
The submit step prints the Modal profile it will bill; check it before jobs start. It also refuses to
resume a job folder saved with another provider, and `collect` skips any non-Modal job.
If Modal runs out mid-round, top up and run the same submit command again (jobs resume).

Next round, if gaps remain: `uv run python scripts/make_rerun.py rerun3 --after rerun2`, then `ROUND=rerun3`.
Never commit `jobs/` or `.env`; never submit a bundle someone else has claimed.

## For the analysis

- Use only Modal results: the first-pass CSVs plus `*.rerun2.csv` (and later rounds), never `rerun1`.
- List the rerun CSVs after the originals; `analysis/load_results.py` renumbers trials across files.
- Always drop `tasks/exclude_analysis.txt`; on TB2 also report the 78 stable tasks (`tasks/tb2_unstable.txt`).
- If Qwen3.5-9B is not rerun, it has 140 trials covering all 89 TB2 tasks unevenly; report it as partial.

## Known issues fixed on this branch

- Resume after preemption failed with "already has a lock.json that does not match": vLLM comes back on a
  new port. `scripts/set_api_base.py` now rewrites the job config, every trial config and `lock.json`.
- vLLM venv install race between parallel jobs (now under a lock); LiteLLM needs a placeholder
  `OPENAI_API_KEY` for local vLLM.
