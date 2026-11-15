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

From the oracle logs and failing tests, three groups:

**a. The solution needs something the Modal sandbox does not allow (15 tasks).** Modal sandboxes run under a
restricted runtime with no privileged kernel features. These tasks are about exactly such features:

| Task | What the oracle could not do |
| --- | --- |
| `tw_291556` | set up a loop device (`losetup: failed to set up loop device`) |
| `tw_312373`, `tw_313581` | run `firewalld` / `ip6tables-restore` |
| `tw_586787`, `tw_650591` | create the bridge interface `runc0` |
| `tw_105786`, `tw_435744`, `tw_582345`, `tw_709166` | run Docker containers or a local registry inside the sandbox |
| `tw_513637`, `tw_661946` | reach a Kubernetes API server |
| `tw_223822` | Splunk refuses the filesystem (`index=_audit on unusable filesystem`) |
| `tw_274399` | `git clone` of a submodule fails on hard links (`hardlink different from source`) |
| `tw_318029` | run `wine` (`Exec format error`) |
| `tw_7829` | `gdb` cannot disable address-space randomization, so its output differs |

These tasks may well work on a local Docker host, but every agent run in E4 uses the same Modal setup, so no
model can pass them there either.

**b. Dependency drift (1 task).** `tw_15324`: `setuptools>=69` cannot be installed for the image's old Python.

**c. Solution and tests disagree, or cause unclear (7 tasks).** `tw_474864` (the test expects the name `ken`,
the solution prints `alpha`), `tw_569867` (the test expects keys the solution's output does not have),
`tw_354080` (the test checks the script text for a specific filter string), `tw_570064`, `tw_717308`,
`tw_347571`, `tw_99185`. These are candidates for A8.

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

## Recommendations

1. **Drop from every analysis (no agent can pass in our setup, or a pass means nothing):** the 6 `build_fail`
   and the 15 sandbox-limited TerminalWorld tasks (section 4a), the `noop_pass` Nemotron task, and the 34
   `dependency_management` Nemotron tasks (their reward depends on whether `pip` is left installed). This
   leaves 79 TerminalWorld and 265 Nemotron tasks. Dropping at analysis time means E4 does not need to be
   rerun; the alternative is to remove them from `tasks/*.txt` before E4 starts and decide whether to draw
   replacements.
2. **Keep the 8 other TerminalWorld `oracle_fail` tasks (sections 4b and 4c), but flag them.** A7 can test
   whether removing them changes ranking agreement, and A8 inspects them.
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
