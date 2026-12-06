# E7: non-LLM sanity runs (oracle and do-nothing agents)

Run 2026-11-15 on Modal (Harbor 0.25.0), every task in `tasks/tb2.txt`, `tasks/terminalworld.txt` and
`tasks/nemotron.txt`.

- **`nop`** (do-nothing agent) on all 489 tasks. It should score 0; a pass means the tests are too loose.
- **`oracle`** (runs the task's reference solution) on TB2 and TerminalWorld. It should score 1; a fail means the
  solution, the tests or the environment is broken. Nemotron tasks ship with an empty `solution/` directory
  (checked on all 300), so `oracle` cannot run there.
- One attempt per task. The 34 failed or timed-out oracle trials were rerun once; all 34 failed again, so none
  of the oracle failures below are flaky.

Totals: 712 trials, 27.6 sandbox-hours, mean 140 s per trial, **$3.54** on Modal. Wall time about 2 h 25 min
(two batches, 10 concurrent trials per job).

Outputs:
- `results/e7_sanity_flags.csv`: one row per task with its flags, best `nop` and `oracle` outcome, image build
  time and the exception (type, phase, first line of the message).
- `results/e7_sanity.csv` and `results/e7_sanity.errors.csv`: the usual collector output.

## Results

| Set | Tasks | ok | unverified | build_fail | verifier_broken | noop_pass | oracle_fail | oracle_timeout |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TB2 | 89 | 78 | – | 0 | 0 | 0 | 9 | 2 |
| TerminalWorld | 100 | 71 | – | 6 | 0 | 0 | 23 | 0 |
| Nemotron | 300 | – | 265 | 0 | 34 | 1 | – | – |

Flag meanings are in the docstring of `analysis/e7_flags.py`. `unverified` means the task built, `nop` scored 0
and there is no reference solution to show the task can be solved.

### 1. Nemotron: the `dependency_management` verifier only works if the agent installs `pip` (34 tasks)

All 34 `dependency_management` tasks in our sample (17 easy, 17 medium) fail the same way under `nop`:
`tests/test.sh` (a runner shared by every Nemotron category) runs `pip install pytest ...` under `set -e`,
the image has no `pip`, and no reward file is written (`RewardFileNotFoundError`).

The missing `pip` is deliberate: every other category's Dockerfile installs `python3-pip`, while the
`dependency_management` Dockerfile is a bare `ubuntu-24-04` image, because installing packages is the task.
So the verifier runs only if the agent happens to leave a system-wide `pip` behind. An agent that solves the
task inside a virtual environment, which some tasks ask for (for example `easy__dependency_management_task_2474`:
"Create a Python virtual environment at `/app/data_env`"), gets no reward even when its work is correct.
The reward on these tasks therefore depends on a side effect, not only on whether the task was solved. That is
11% of the Nemotron sample.

### 2. Nemotron: one task the do-nothing agent passes

`medium__debugging_task_0088` asks the agent to fix a concurrency bug in `/app/process_logs.py`. The buggy
script as shipped passes all 6 tests, so a pass on this task says nothing about the agent.

### 3. TerminalWorld: 6 tasks do not build

From the Modal build logs (`modal image logs <image id>`):

| Task | Base image | Cause |
| --- | --- | --- |
| `tw_247983` | `julia:1.0` | `apt-get install` of Debian 11 (bullseye) security packages returns 404 |
| `tw_593620` | `debian:bullseye` | same |
| `tw_678026` | `node:18-bullseye` | same |
| `tw_744060` | `python:3.8-slim-bullseye` | same (also failed on local Docker on 2026-11-05, see `docs/runnability.md`) |
| `tw_332013` | `node:20-slim` | `npm install extra-iterable` fails: dependency `@jsr/nodef__extra-function` is not in the npm registry |
| `tw_304271` | compose | invalid compose file: service `stapp03` declares both `network_mode` and `networks` |

Four of the six are the same failure: the image's apt index still lists Debian 11 security updates that the
mirror no longer serves. This fits Debian 11 reaching end of life with its packages moving to the archive
(an inference; not checked against Debian's announcements). Two TB2 verifiers hit the same 404s (section 5). The two arm64-only failures from that pilot (`tw_165299`, `tw_479372`) build and pass
on Modal, which runs amd64.

### 4. TerminalWorld: 23 tasks whose reference solution fails

`tw_105786`, `tw_15324`, `tw_223822`, `tw_274399`, `tw_291556`, `tw_312373`, `tw_313581`, `tw_318029`,
`tw_347571`, `tw_354080`, `tw_435744`, `tw_474864`, `tw_513637`, `tw_569867`, `tw_570064`, `tw_582345`,
`tw_586787`, `tw_650591`, `tw_661946`, `tw_709166`, `tw_717308`, `tw_7829`, `tw_99185`.

**An oracle failure here does not mean the task is unsolvable.** A first reading of the oracle logs put 15
of these tasks down to Modal sandbox limits. The E4 runs (2026-11-15/16) showed that was mostly wrong:
DeepSeek-V3.2 passed 10 of the 23 and gpt-oss-120b passed 4. Each task was then checked against the oracle
log, the failing tests and the trajectory of a passing agent. The TerminalWorld reference solutions are often
wrong, so they are not a reliable signal on their own.

**Update (A8, 2026-11-25):** 14 of these 23 reference solutions are labelled as partial by their own comments
(for example "Partial solve 2: ..."), so their oracle failure is by construction. See `docs/a8-review.md`,
finding 6.

**a. The reference solution is wrong or fragile; agents pass (10 tasks).**

| Task | Why the oracle failed | How an agent passed (DeepSeek / gpt-oss passes out of 2) |
| --- | --- | --- |
| `tw_312373` | uses `firewall-cmd`, which needs a running daemon, so the rich rule never reaches the config | wrote the rules with `firewall-offline-cmd` (1 / 0) |
| `tw_313581` | starts `firewalld` with `systemctl`; there is no systemd | started `dbus-daemon` and `firewalld` by hand (1 / 0) |
| `tw_274399` | `git submodule add` fails on hard links | set `GIT_CLONE_HARDLINKS=false` (1 / 0) |
| `tw_318029` | runs a Windows tool under `wine` | built `fastcoll` from source (1 / 0) |
| `tw_435744` | publishes the registry with `-p 5000:5000`, which does not work in the sandbox | ran the registry so that `localhost:5000` was reachable (2 / 2) |
| `tw_582345` | bug: an empty variable produces the tag `localhost:/bbrc` | ran the registry with `--network host` (2 / 2) |
| `tw_709166` | calls `dockdiver` with the wrong arguments | (1 / 1) |
| `tw_354080` | the script lacks the literal filter string the test looks for | (1 / 2) |
| `tw_569867` | writes 2 of the 5 required keys | (1 / 0) |
| `tw_99185` | `bosh create release` does not produce a dev release | added `--force --name cf` (1 / 0) |

Docker and `firewalld` do run inside the Modal sandbox; publishing container ports with `-p` does not.

**b. Sandbox limits confirmed or likely (5 tasks).** No agent has passed these yet.

| Task | Evidence |
| --- | --- |
| `tw_661946` | confirmed: k3s needs `/dev/kmsg`, and `sysctl` writes return `operation not permitted` |
| `tw_223822` | confirmed: Splunk calls the filesystem unusable, and `mount` returns `Operation not permitted` |
| `tw_586787`, `tw_650591` | likely: the test checks for the bridge `runc0`, which does not survive in the sandbox |
| `tw_105786` | likely: the test checks a Docker port mapping (`-p`), which the sandbox does not support |

**c. Not resolved (8 tasks).** No agent has passed these yet.
- `tw_513637` (only the ClusterRoleBinding test fails) and `tw_7829` (the agent compiled without `-g`): the
  oracle hit sandbox errors, but the agent failures are not clearly caused by the sandbox.
- `tw_15324`: dependency drift (`setuptools>=69` cannot be installed for the image's old Python).
- `tw_474864` (the test expects the name `ken`, the solution prints `alpha`), `tw_570064`, `tw_717308`,
  `tw_347571`. These are candidates for A8.
- `tw_291556`: see section 6.

### 5. TB2: 11 tasks whose reference solution no longer passes

Oracle fails: `build-cython-ext`, `build-pmars`, `custom-memory-heap-crash`, `make-doom-for-mips`,
`mcmc-sampling-stan`, `protein-assembly`, `qemu-alpine-ssh`, `qemu-startup`, `rstan-to-pystan`.
Oracle timeouts: `caffe-cifar-10` (1,200 s), `crack-7z-hash` (900 s).

These are not broken tasks in the usual sense. The public Terminus-2 runs (2025-11 to 2026-02, the six models in
`results/tb2_public.csv` on branch `p4-clean-public-tb2`) passed 9 of the 11 at least once, at a combined 33%
pass rate on these tasks (the 89-task average is 30%). The TB2 tasks are pinned to registry commit `69671fba`,
but the packages they download at build and test time are not. Two causes:

**Dependency drift (8 tasks).**

| Task | What broke |
| --- | --- |
| `build-pmars` | pinned `dpkg-dev 1.22.21` no longer available, so pmars is never built |
| `rstan-to-pystan` | pinned `curl 8.5.0-2ubuntu10.6` no longer available; the script stops before producing output |
| `make-doom-for-mips` | Debian 12 packages (`libc6 2.36-9+deb12u13`, ...) return 404 |
| `qemu-startup`, `qemu-alpine-ssh` | the oracle works (Alpine boots), but the **verifier** cannot install `curl` (Debian 11 security 404), so `uvx` and the tests never run |
| `mcmc-sampling-stan` | `rstan` fails to install, so nothing after it runs |
| `build-cython-ext` | 10 of 11 tests pass; 1 of the 17 upstream pyknotid repository tests now fails |
| `protein-assembly` | `dnachisel` cannot satisfy the translation constraint (`NoSolutionError`), so `gblock.txt` is never written; likely a package version change (not confirmed) |

**Sandbox speed or permissions (3 tasks).**

| Task | What happened |
| --- | --- |
| `caffe-cifar-10` | building Caffe and training on 1 CPU / 2 GB did not finish within 1,200 s (public pass rate 0/33) |
| `crack-7z-hash` | `john` (built without OpenMP) on 1 CPU did not find the password within 900 s |
| `custom-memory-heap-crash` | after the fix the release build still crashes; `ulimit -c` is not permitted in the sandbox, so the runtime differs from where the task was made |

Agents can sometimes work around this: in E2 (2026-11-14) gpt-oss-120b still passed `build-pmars` 2 of 3 and
`rstan-to-pystan` 1 of 3 times.

### 6. TerminalWorld: 3 tasks where Terminus-2 cannot start (found in E4)

These pass the `nop` and `oracle` checks but give no reward to any Terminus-2 run, in both trials of
DeepSeek-V3.2 and of gpt-oss-120b:

| Task | Error |
| --- | --- |
| `tw_291556`, `tw_425218` | `RuntimeError: Failed to start tmux session. Error: bash: tmux: command not found` |
| `tw_24507` | `AgentSetupTimeoutError`: agent setup timed out after 360 s |

The non-LLM agents do not use tmux, so E7 could not catch these.

## Recommendations

1. **Drop from every analysis (no reward in our setup, or a pass means nothing):** the 6 TerminalWorld
   `build_fail` tasks and the 3 where Terminus-2 cannot start (section 6), the `noop_pass` Nemotron task,
   and the 34 `dependency_management` Nemotron tasks (their reward depends on whether `pip` is left
   installed). This leaves 91 TerminalWorld and 265 Nemotron tasks. Drop them at analysis time, so E4 does
   not need to be rerun.
2. **Keep the other 22 TerminalWorld `oracle_fail` tasks (sections 4a to 4c).** Do not drop a task only
   because its oracle fails: agents pass 10 of them. Flag the 5 sandbox-limited tasks (section 4b); A7 can
   test whether removing them changes ranking agreement, and A8 inspects the unresolved ones (section 4c).
   Limitations should say that the TerminalWorld reference solutions are unreliable.
3. **TB2 drift affects E5.** Our new TB2 runs (Qwen3-8B, Nemotron-Terminal-8B, Qwen3.5-9B) face these 11 tasks
   in their 2026-11 state, while the public models faced them in a working state. Comparing those models with
   the public ones on all 89 tasks biases against our models. Report TB2 results on the 78 stable tasks as well
   as on all 89, and use the 78-task version wherever our runs are ranked against public runs.
4. The Nemotron sample has no `dependency_management` tasks left after step 1. A3 should say so when it
   compares categories.

## Reproduce

```bash
uv run python scripts/prepare_tasks.py
uv run python scripts/make_job.py --tier sanity --models nop,oracle
for c in configs/jobs/*__sanity.yaml; do uv run harbor run -c "$c" -n 10 -r 1 -q & done; wait
uv run python analysis/e7_flags.py jobs/*__sanity --out results/e7_sanity_flags.csv \
    --rerun-out rerun.txt
# rerun the listed oracle trials into jobs/<set>__oracle__sanity-rerun, then pool both:
uv run python analysis/e7_flags.py jobs/*__sanity jobs/*__sanity-rerun --out results/e7_sanity_flags.csv
uv run python scripts/collect_results.py jobs/*__sanity jobs/*__sanity-rerun --out results/e7_sanity.csv
```
