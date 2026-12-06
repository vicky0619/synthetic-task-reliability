# P2 handover: E4 (DeepSeek), E5, E6, A4 and A5 status

Status as of 2026-11-21. Owner: P2. Branch: `p2`.

**A4 and A5 are done (2026-11-21; A5 rerun 2026-11-24 with Qwen3.5-9B's Modal E4 results).** Read `results/a4_a5_findings.md` for takeaways, figures and caveats.

- **A4:** fine-tuning on Nemotron data inflates the Nemotron gain to +27.3 pp, against +6.7 pp on TB2.
  The difference is +20.5 pp, 95% CI [12.6, 28.1].
- **A5:** no generator self-preference. DeepSeek-V3.2's relative standing *drops* on Nemotron versus TB2
  (log-odds shift −0.81, CI [−1.33, −0.43]).

`origin/week1-pilot` is merged into `p2`, so `results/e4_*.csv` holds every E4 model. The glob also matches
`e4_qwen3.5-9b.sail.csv`; `analysis/load_results.py` skips `*.sail.csv`, so it isn't loaded.

## Where things stand

**All runs are done** (first pass on 2026-11-17, plus round `rerun2` for the gaps, all on Modal).
**1,715 of 1,801 planned E5/E6 trials** have a reward. No trial was lost to Modal credit in `rerun2`;
the 86 still missing are task-side errors or timeouts with no reward, which a rerun is unlikely to fix
(see "Trials still missing"), so no further round is planned.

| Exp | Model | Task set | Planned | Scored | Pass rate | Missing |
| --- | --- | --- | --- | --- | --- | --- |
| E4 (for P1) | deepseek-v3.2 | Nemotron (rest) | 224 | 207 | 35.7% | 17 (task-side errors) |
| E6 | qwen3-8b | Nemotron | 300 | 274 | 6.9% | 26 |
| E6 | qwen3-8b | TerminalWorld | 200 | 182 | 13.2% | 18 |
| E6 | nemotron-terminal-8b | Nemotron | 300 | 279 | 34.1% | 21 |
| E6 | nemotron-terminal-8b | TerminalWorld | 200 | 182 | 22.5% | 18 |
| E5 | qwen3-8b | TB2 | 267 | 265 | 3.0% (paper 2.5%) | 2 |
| E5 | nemotron-terminal-8b | TB2 | 267 | 266 | 9.8% (paper 13.0%) | 1 |
| E5 | qwen3.5-9b | TB2 | 267 | 267 | 21.3% | 0 |

Pass rates are over all scored trials (first pass + `rerun2`), before `tasks/exclude_analysis.txt`.

### Trials still missing

- **TerminalWorld (both models):** four tasks are broken in our Modal setup.
  `tw_304271` (invalid compose file: `network_mode` and `networks` together) and `tw_291556`
  (no `tmux` in the image) are already in `tasks/exclude_analysis.txt`. **`tw_425218` (no `tmux`) and
  `tw_24507` (agent setup times out after 360 s) are not yet listed there**; P3 owns that file.
- **Nemotron set:** mostly `AgentTimeoutError` where the verifier then produced no reward, plus a few
  `RewardFileNotFoundError`. These tasks timed out on every first-pass attempt too. The collector treats
  them as missing, not as fails (`analysis/load_results.py`); the group should decide which to report.
- Per-trial details: `results/*.errors.csv` (first pass) and `results/*.rerun2.errors.csv`.

`AgentTimeoutError` itself is normal: each task's own time limit applies (Terminus-2 defaults, as in the
public TB2 runs). Most timed-out trials are still verified and scored; in `rerun2`, 169 of 191 were.

### Result files (committed)

| File | Contents |
| --- | --- |
| `results/nemotron__deepseek-v3.2__full-1794896883.csv` (+ `.errors.csv`) | E4 DeepSeek-V3.2 on `tasks/e4_deepseek_nemotron_rest.txt`, for P1 |
| `results/e6_qwen3-8b.csv`, `results/e6_nemotron-terminal-8b.csv` (+ `.errors.csv`) | E6, Nemotron + TerminalWorld |
| `results/e5_tb2.csv` (+ `.errors.csv`) | E5, all three models on TB2 |
| `results/e6_qwen3-8b.rerun2.csv`, `results/e6_nemotron-terminal-8b.rerun2.csv`, `results/e5_tb2.rerun2.csv` (+ `.errors.csv`) | `rerun2` gap trials; load after the first-pass CSVs |
| `results/smoke_p2.csv` | E5/E6 smoke tests (1 task each) |
| `results/e4_*.csv` (from `week1-pilot`) | E4 for every model. `e4_deepseek-v3.2.csv` already includes the `nemotron__deepseek-v3.2__*` runs; don't load both |
| `results/a4_inflation.csv`, `results/a4_inflation_tb2stable.csv` | A4 main (all 89 TB2 tasks, with by-stratum rows) and the 78-stable-task check |
| `results/a5_self_preference.csv` | A5 per model and set: pass rate, rank, z, relative log-odds, shift vs TB2 |
| `results/a4_a5_tables.md`, `results/a4_a5_findings.md` | Report tables, and the write-up for the team |
| `figures/a4_gain_by_set.png`, `figures/a4_nemotron_strata.png`, `figures/a5_pass_rate_by_set.png`, `figures/a5_shift_vs_tb2.png` | A4/A5 figures (`analysis/a4_a5_plots.py`) |

Columns: `model, task_set, task_id, trial, pass, tokens_in, tokens_out, wall_time, cost`. Errors files list
trials with no reward and their exception type.

### Cost so far

- **Modal: $289** (sandboxes for every run, including E4). The plan estimated $80–170. Effective rate:
  about **$0.72 per trial-hour** of agent wall time (includes image builds and errored trials).
- **Fireworks: about $93** (DeepSeek-V3.2 deployment, 87 min at about $64/h). Deployment deleted; nothing left running.
- Babel GPUs (vLLM for the 8–9B models) are free.

## Round `rerun2` (done 2026-11-18): 13 jobs, 333 trials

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

`rerun2` ran on a teammate's Modal workspace (both phases), Slurm jobs 11195187–96 and 11197179–81.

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

**After any round, check for leftover sandboxes.** When a job is preempted and resumes, Harbor restarts the
unfinished trials but never terminates their old sandboxes; they keep billing. `rerun2` left 64 of them
(terminated 2026-11-18). `modal container list` does not show sandboxes. Check the `__harbor__` app instead:
`MODAL_PROFILE=<name> uv run modal app list --json` (its `tasks` must be 0 when nothing is running), or
`modal.Sandbox.list(app_id=...)` in Python.

## For the analysis

- Use only Modal results: the first-pass CSVs plus `*.rerun2.csv` (and later rounds), never `rerun1`.
- List the rerun CSVs after the originals; `analysis/load_results.py` renumbers trials across files.
- Always drop `tasks/exclude_analysis.txt`; on TB2 also report the 78 stable tasks (`tasks/tb2_unstable.txt`).
- Pass `--max-trials 3` when public TB2 (5 trials per task) is compared with our runs (3).
- A4/A5 commands: `docs/e5-e6-runs.md`, Step 5.
- **Sandbox check:** Qwen3.5-9B's E4 runs were first on Sail; P1 reran them on Modal, so every result is
  now Modal. A paired Sail vs Modal comparison on the same 87 TB2 tasks is in `results/sandbox_check/`
  (Sail about 4 pp lower, CI includes zero); P1 found +3.0 pp for Modal on Nemotron (CI [−1.1, +7.2]).

## Trajectories for A8/A9 (for P3)

Uploaded 2026-11-21 to P3's Drive folder `traj_upload`: 21 archives, one per Harbor job, 0.18 GB in total.
They cover only the runs behind the committed results (Modal). Left out on purpose: `*-rerun1-*` (Sail, unused),
`*pilot-smoke*` / `*smoke*` and `sail-oracle-check-*` (setup checks).

**Name format:** `<task_set>__<model>__<round>.tgz`. It unpacks to `<job>/`, the same name without `.tgz`.

- `full`: the first pass (2026-11-17).
- `full-rerun2-n<N>`: round `rerun2` (2026-11-18), the gap trials only. `N` is the number of trials per task
  in that job, because `scripts/make_rerun.py` groups the gap tasks by how many trials each one still needed.
  The task lists are `tasks/rerun2/<set>__<model>.need<N>.txt`.
- A task can show up in both `full` and a `rerun2` job. Together they hold all its trials; the results CSVs
  load the original first, then the rerun.

| Archive (`.tgz`) | Exp | Model | Task set | Results CSV |
| --- | --- | --- | --- | --- |
| `nemotron__deepseek-v3.2__full-1794896883` | E4 (for P1) | deepseek-v3.2 | Nemotron (224 of the rest, `tasks/e4_deepseek_nemotron_rest.txt`) | `results/nemotron__deepseek-v3.2__full-1794896883.csv`, merged into `results/e4_deepseek-v3.2.csv` |
| `nemotron__qwen3-8b__full` | E6 | qwen3-8b | Nemotron | `results/e6_qwen3-8b.csv` |
| `nemotron__qwen3-8b__full-rerun2-n1` | E6 | qwen3-8b | Nemotron | `results/e6_qwen3-8b.rerun2.csv` |
| `terminalworld__qwen3-8b__full` | E6 | qwen3-8b | TerminalWorld | `results/e6_qwen3-8b.csv` |
| `terminalworld__qwen3-8b__full-rerun2-n1`, `-n2` | E6 | qwen3-8b | TerminalWorld | `results/e6_qwen3-8b.rerun2.csv` |
| `nemotron__nemotron-terminal-8b__full` | E6 | nemotron-terminal-8b | Nemotron | `results/e6_nemotron-terminal-8b.csv` |
| `nemotron__nemotron-terminal-8b__full-rerun2-n1` | E6 | nemotron-terminal-8b | Nemotron | `results/e6_nemotron-terminal-8b.rerun2.csv` |
| `terminalworld__nemotron-terminal-8b__full` | E6 | nemotron-terminal-8b | TerminalWorld | `results/e6_nemotron-terminal-8b.csv` |
| `terminalworld__nemotron-terminal-8b__full-rerun2-n1`, `-n2` | E6 | nemotron-terminal-8b | TerminalWorld | `results/e6_nemotron-terminal-8b.rerun2.csv` |
| `tb2__qwen3-8b__full` | E5 | qwen3-8b | TB2 | `results/e5_tb2.csv` |
| `tb2__qwen3-8b__full-rerun2-n1`, `-n2`, `-n3` | E5 | qwen3-8b | TB2 | `results/e5_tb2.rerun2.csv` |
| `tb2__nemotron-terminal-8b__full` | E5 | nemotron-terminal-8b | TB2 | `results/e5_tb2.csv` |
| `tb2__nemotron-terminal-8b__full-rerun2-n1` | E5 | nemotron-terminal-8b | TB2 | `results/e5_tb2.rerun2.csv` |
| `tb2__qwen3.5-9b__full` | E5 | qwen3.5-9b | TB2 | `results/e5_tb2.csv` |
| `tb2__qwen3.5-9b__full-rerun2-n1`, `-n2`, `-n3` | E5 | qwen3.5-9b | TB2 | `results/e5_tb2.rerun2.csv` |

**Inside a job:** `job.log` and `config.json`, plus one folder per trial named `<task_id>__<random suffix>`
(for example `tw_24507__T9Wr5Z3`), containing:
- `agent/trajectory.json`: the Terminus-2 steps (the one to parse for A9).
- `agent/terminus_2.pane`, `agent/recording.cast`: the terminal screen and the asciinema recording.
- `verifier/reward.txt`, `verifier/test-stdout.txt`, `verifier/ctrf.json`: the score and the test output.
- `result.json`, `trial.log`, `exception.txt`: `exception.txt` exists only when the trial raised an error,
  such as `AgentTimeoutError`. Trials with no reward are listed in `results/*.errors.csv`.

The key scan from P3's instructions matched only the fake key that ships with TB2 `sanitize-git-repo`. It shows
up in that task's own files and, through the agent's commands, in 4 TB2 `job.log` files.

## Known issues fixed on this branch

- Resume after preemption failed with "already has a lock.json that does not match": vLLM comes back on a
  new port. `scripts/set_api_base.py` now rewrites the job config, every trial config and `lock.json`.
- vLLM venv install race between parallel jobs (now under a lock); LiteLLM needs a placeholder
  `OPENAI_API_KEY` for local vLLM.
