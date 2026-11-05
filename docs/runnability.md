# Task runnability: no-LLM smoke test (2026-11-05)

Setup: local Docker Desktop on Apple Silicon (aarch64, 8 CPUs, about 8 GB), `-e docker -n 2`, agents `nop` and `oracle` only (no LLM calls, no credit spent). Raw summaries: `results/smoke_nop.csv`, `results/smoke_nop.errors.csv`, `results/smoke_oracle.csv`. Pilot jobs: `jobs/<set>__nop__pilot` (not committed).

## Summary

| Set | Tasks tried | Built and ran verifier | `nop` passes | Failures |
| --- | --- | --- | --- | --- |
| Terminal-Bench 2.0 | 10 | 10 | 0 | none |
| TerminalWorld | 10 | 7 | 0 | 3 build failures (2 `arch`-related, 1 not arch, see below) |
| Nemotron | 10 | 10 | 0 | 1 verifier failure (no reward file) |

Total: 30 trials, 26 with a reward, 4 error rows, 0 unfinished. No `nop` pass anywhere, so there are no loose-test candidates in this 30-task sample.

Nemotron stop rule: 0 of 10 Nemotron tasks failed to build, so the BLOCKED threshold (more than 2) is not met. The one Nemotron problem is a broken verifier, a task-quality finding, not a build failure.

## Error types seen

| Task | Set | Exception | Cause | Class |
| --- | --- | --- | --- | --- |
| tw_165299 | TerminalWorld | RuntimeError (docker build) | `apt` package `chezscheme` has no arm64 candidate on Ubuntu 22.04 | `arch`. Under `linux/amd64` emulation the oracle passes (reward 1.0, 79.7 s) and `nop` builds and scores 0. |
| tw_479372 | TerminalWorld | RuntimeError (docker build) | Dockerfile downloads a `linux-amd64` Go tarball, then compiles SingularityCE from source | `arch` (hard-coded amd64 binary). An amd64-emulated re-run had not finished the SingularityCE compile after more than 35 minutes, so I stopped it. Result under emulation unknown. |
| tw_744060 | TerminalWorld | RuntimeError (docker build) | `apt` returns 404 for pinned Debian 11 security package versions (`perl-base`, `git`, `libcurl3-gnutls`) | Not arch: fails identically under `linux/amd64`. The base image is stale and will likely fail on any provider unless the image tag is updated. |
| easy__dependency_management_task_0885 | Nemotron | RewardFileNotFoundError | Image builds, but `tests/test.sh` runs `pip install ...` and the image has no `pip` (`pip: command not found`, `set -e` aborts), so no reward file is written | Broken task (verifier cannot run); unsolvable for every agent. |

The sandbox-provider re-run was not attempted, as instructed.

## Build time (from `result.json` `environment_setup`)

| Set | Mean over successful builds | Median | Range |
| --- | --- | --- | --- |
| TB2 (n=10) | 39.5 s | 7.2 s | 2 to 232 s |
| TerminalWorld (n=7) | 195.5 s | 48 s | 14 to 1036 s |
| Nemotron (n=9 with a reward) | 1885 s (31 min) | 1630 s | 17 to 4110 s |

Notes:
- TB2 uses prebuilt images (`alexgshaw/*`), so its time is mostly image pull. Image platform was not inspected; all 10 ran without errors.
- Nemotron and TerminalWorld build from Dockerfiles. Most Nemotron builds took 12 to 68 minutes (apt-heavy images with ffmpeg and imagemagick, two builds in parallel on a shared Docker VM), so the Nemotron pilot job took about 2 h 40 min and the timing is noisy. The first Nemotron task alone built in 17 s. A 300-task Nemotron run on this laptop is not practical; use the sandbox provider.

## Single-task smoke checks

- `nemotron__nop__smoke` (easy__data_querying_task_3238): reward 0.0, 83 s end to end.
- `terminalworld__nop__smoke` (tw_165299): failed to build natively (`arch`).
- `tb2__nop__smoke` (cancel-async-tasks): reward 0.0, 23 s.
- `terminalworld__oracle__smoke` (tw_165299, with `DOCKER_DEFAULT_PLATFORM=linux/amd64`): `pass=1`, so the rewritten `task.toml`, build, verifier and collector work together. Natively this task cannot build on this machine.

## Does `collect_results.py` match real `result.json` files?

Yes for the fields it reads, checked on all 30 pilot trials plus the smoke jobs.
- `verifier_result.rewards.reward` is where the reward is (0.0 for every nop trial).
- `agent_result` exists for trials that reached the agent phase; for `nop` all its fields (`n_input_tokens`, `n_output_tokens`, `cost_usd`) are `null`, giving empty cells. It is `null` when the build failed, which the collector handles.
- `exception_info` is a dict with `exception_type` and `exception_message` on failure, else `null`. Build failures have `verifier_result: null` and land in the errors CSV with the right type.
- Unfinished count was 0 once jobs completed.

Problems found (collector not changed, as instructed):
1. **`task_id` can differ from the task directory name.** The collector uses `task_name`, which Harbor takes from `name` in `task.toml` when present. `tw_522753` has `name = "terminalworld/522753"`, so its row has `task_id = terminalworld/522753`, not `tw_522753` as in `tasks/pilot_terminalworld.txt`. Two other TerminalWorld tasks also carry a name (`TerminalWorld/449421`, `terminalworld/split-mp3-cddb-126420`). Joining results to task lists or hand labels by ID will silently drop these. Fix by using the basename of `task_id.path`, or by normalising names in the task rewrite.
2. **`wall_time` includes image build.** It is `finished_at - started_at` of the trial, which includes `environment_setup`; for nop on Nemotron it is dominated by build. Cost and time analysis should subtract `environment_setup` or use `agent_execution` timing.
3. Retries (`max_retries: 2`) never appeared in the final job directories, so retry handling was not exercised.

## Operational notes

- `--config` plus `-n 2 -e docker` overrides the YAML's `environment.type: modal` and concurrency correctly.
- Two `harbor run` processes on the same job name corrupt the job directory. I hit this once, killed everything, deleted `jobs/*__nop__pilot`, and re-ran cleanly.
- Disk free stayed between 12 and 38 GB, never below 8 GB. I removed only the pulled `alexgshaw/*` TB2 images after the TB2 job and the containers and networks of the killed run.
