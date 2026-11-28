# A8: manual review of problem tasks

Data: `results/a8_review.csv` (one row per task), `results/a8_flagged.txt` (the tasks with a defect, for A7).
Helper: `analysis/a8_inspect.py` (test in `tests/test_a8_inspect.py`). Reviewed 2026-11-25 by P3; Qwen3.5-9B's
trials added 2026-11-26. Trials as in A9 (`docs/a9-failures.md`).

## Setup

- **Sample (20 tasks).** Chosen because they looked suspicious, so the shares below describe this sample,
  not the whole task sets.
  - The 6 unresolved TerminalWorld tasks from E7 section 4c (`tw_15324` is already explained there and
    is not repeated here).
  - 6 tasks with negative discrimination in A6 (the 3 most negative TerminalWorld tasks and 3 Nemotron
    tasks, including the most negative one).
  - 5 tasks that every model fails, drawn at random from `results/a6_low_disc.txt` (3 Nemotron, 2
    TerminalWorld, seed 25).
  - 3 candidates for the poster examples panel: `tw_582345`, `tw_312373`, and Nemotron
    `medium__debugging_task_0088` (from E7, already excluded).
- **What was read.** For each task: the instruction, the tests and the reference solution. For each of
  its trials (12 per TerminalWorld task, 6 per Nemotron task): the failing tests, their assertion messages
  and the agent's commands. Where a verdict depended on it, a passing trajectory or an external URL was
  also checked.
- **Models.** DeepSeek-V3.2, gpt-oss-120b, gpt-oss-20b, Nemotron-Terminal-8B, Qwen3-8B and Qwen3.5-9B.
  Qwen3.5-9B was added after the first review. Its 4 passes and its failures on 4497 and 2336 were read
  and support the verdicts (see the evidence column).

**Categories.** The first matching one is the main category; a second one goes in `also`.

| Category | Meaning |
| --- | --- |
| `test_broken` | The test cannot be passed by a correct solution, or it checks something the instruction contradicts |
| `test_too_strict` | The test requires one specific form where the instruction allows several, or a detail the instruction never states |
| `test_too_loose` | The test passes work that does not do what the instruction asks |
| `instruction_unclear` | The test needs a step or convention that the instruction does not mention |
| `environment_bug` | The sandbox cannot do what the instruction requires |
| `reference_solution_wrong` | The reference solution fails or is incomplete (E7's category) |
| `task_ok` | The task is fair: the failures are the agents' own mistakes |

## Results

| Category | Tasks | Examples |
| --- | ---: | --- |
| `test_broken` | 5 | Nemotron 2493, 2473, 2336, 4497; `tw_570064` |
| `test_too_strict` | 5 | `tw_7829`, `tw_8593`, `tw_474864`, `tw_296822`, `tw_513637` |
| `test_too_loose` | 3 (+4 as `also`) | `tw_684031`, `tw_582345`, Nemotron 0088 |
| `instruction_unclear` | 2 | `tw_717308`, `tw_768161` |
| `environment_bug` | 1 | `tw_312373` |
| `task_ok` | 4 | `tw_347571`, `tw_486982`, Nemotron 1982, 3953 |

Each task's evidence is in `results/a8_review.csv`. The clearest cases:

| Task | Defect |
| --- | --- |
| `tw_570064` | `test_state.py` is a SyntaxError on the verifier's Python (a backslash inside an f-string, legal only from 3.12). No test runs, so no agent can pass |
| Nemotron `medium__scientific_computing_task_2493` | The Barnes-Hut accuracy test checks its own stub, which returns zero force, not the agent's code. Its error is always 1.00 |
| Nemotron `easy__scientific_computing_task_4497` | The instruction and its example use explicit Euler; the test checks semi-implicit Euler. The four models that followed the instruction fail at step 1; gpt-oss-20b passed by not following it |
| Nemotron `medium__scientific_computing_task_2336` | Four correct implementations give the same 17,059,604.93% energy change, so the 1% bound cannot be met. Qwen3-8B passed only because a bug wrote a single output row, which skips the check |
| `tw_7829` | The test requires the binary at `/app/a.out`, which the instruction never names. 5 trials found the right root cause and failed only on this |
| `tw_8593` | The instruction says the working directory "can be anywhere"; the test requires `/root/st-0.4.1` |
| `tw_582345` | The test only checks that `push_result.txt` says `push_verified`. One trial passed although its own final message says the push failed |

## Findings

1. **16 of the 20 reviewed tasks have a defect, and 13 of the 16 are in the tests.** Instructions (2) and
   the environment (1) account for the rest. Only 4 tasks are fair and simply hard.
2. **The two generators fail in different ways.**
   - **Nemotron.** All 4 of its defects are broken tests: numeric checks that contradict the instruction
     or cannot be met with the given input. Nemotron ships no reference solution, so nothing ever ran
     these tests against a correct answer.
   - **TerminalWorld.** Its tests mostly check details the instruction leaves open: a file name, a
     directory, an option spelling, a keyword in a message, or a `git push`.
3. **Negative discrimination comes from defects, not from weaker models being better.**
   - 5 of the 6 negative-discrimination tasks have a defect that either fails models which follow the
     instruction (4497, 8593, 296822) or passes work that is wrong (2336, 684031).
   - The sixth (Nemotron 3953) is noise from 4 scored models.
4. **Many "all models fail" tasks are unsolvable rather than hard.** Of the 10 reviewed tasks that no
   model passes, 7 have a defect (3 broken tests, 2 tests too strict, 2 unclear instructions). In at
   least 4 of them (`tw_7829`, `tw_474864`, `tw_717308`, Nemotron 2473) some trials did the work the
   instruction asks for and failed only on the defect. So A6's all-fail shares overstate difficulty, by
   an unknown amount.
5. **Loose tests reward claims instead of work.**
   - In 7 tasks the test can be passed without doing the task:
     - a success marker written after a failed push (`tw_582345`)
     - keyword matches on a Python file (`tw_684031`)
     - an answer computed outside the required tool (`tw_296822`)
     - a config written offline for a daemon that never runs (`tw_312373`)
     - a one-row output that skips the energy check (Nemotron 2336)
     - any hex number accepted as the crash address (`tw_7829`)
     - the no-op pass (Nemotron 0088)
   - One gpt-oss-120b trial on `tw_486982` also wrote `verified` without verifying; there the test
     caught it.
6. **14 of the 100 TerminalWorld reference solutions are labelled as partial by their own comments.**
   - Examples: "Partial solve 2: ... runs daftarnama.sh with wrong arguments", "Partial: ... does NOT copy
     to /app/result.txt".
   - All 14 are among E7's 23 oracle failures (section 4), so for these the oracle failure is by
     construction. It is not evidence about the sandbox or about how hard the task is.
   - The list: `tw_312373`, `tw_313581`, `tw_347571`, `tw_354080`, `tw_435744`, `tw_474864`,
     `tw_503273`, `tw_513637`, `tw_569867`, `tw_570064`, `tw_709166`, `tw_717308`, `tw_7829`,
     `tw_99185`.
7. **Effect on A6.** Dropping the 15 flagged tasks (`results/a8_flagged.txt`; 0088 is already excluded)
   changes the 1-trial numbers as follows:

   | | Nemotron | TerminalWorld | TB2 |
   | --- | --- | --- | --- |
   | Mean discrimination | 0.55 → 0.57 | 0.44 → 0.49 | 0.60 (unchanged) |
   | Negative discrimination share | 4.4% → 3.0% | 11.5% → 8.7% | 2.6% (unchanged) |
   | All-fail share | 0.46 (unchanged) | 0.41 → 0.40 | 0.50 (unchanged) |

   Only reviewed tasks were dropped, so this is a lower bound on the effect of task defects.

## Poster examples panel

1. **The test checks its own code, not the agent's** (Nemotron `medium__scientific_computing_task_2493`).
   Every model fails, whatever it writes.
2. **The agent finds the bug, the test wants a file name** (`tw_7829`). The report names `compras`,
   `clientes.cpp:42` and `cadastrar_cliente`, which is correct, and still fails, because the binary is not
   called `a.out`.
3. **A pass for a failed push** (`tw_582345`). The agent writes `push_verified` after "connection refused"
   and gets reward 1.

## For A7 and Limitations

- **A7:** `results/a8_flagged.txt` (15 tasks, same format as `tasks/exclude_analysis.txt`). It can be passed
  to `analysis/a6_items.py --exclude` like the other lists.
- **Limitations:**
  - **Rewards on synthetic tasks measure test quirks as well as ability.** Many tests are wrong, too
    strict or too loose. Suspicious tasks are an easy place to find these defects.
  - **The TerminalWorld oracle is unreliable by design** for the 14 partial reference solutions.

## Caveats

- **One reviewer.** The plan's check by a second person (5 tasks) is still open. The `test_broken`
  verdicts rest on reproducible evidence (a SyntaxError, a stub, the same wrong number from three
  models). The `test_too_strict` and `instruction_unclear` verdicts are judgment calls.
- **Not a random sample of all tasks.** The defect share here does not estimate the defect rate of
  Nemotron or TerminalWorld.
- **Live URLs.** Two verdicts (`tw_347571`, `tw_486982`) relied on URLs that worked on 2026-11-25.

## Reproduce

```bash
# One task: instruction, tests, reference solution, and each trial's failing tests and last message.
uv run python analysis/a8_inspect.py terminalworld tw_7829
# Effect on A6 (1 trial) of dropping the flagged tasks.
FILES=(results/e4_deepseek-v3.2.csv results/e4_gpt-oss-120b.csv results/e4_gpt-oss-20b.csv
  results/e4_qwen3.5-9b.csv results/e6_qwen3-8b.csv results/e6_qwen3-8b.rerun2.csv
  results/e6_nemotron-terminal-8b.csv results/e6_nemotron-terminal-8b.rerun2.csv
  results/tb2_public.csv results/e5_tb2.csv results/e5_tb2.rerun2.csv)
uv run python analysis/a6_items.py "${FILES[@]}" --exclude tasks/exclude_analysis.txt \
    --exclude tasks/tb2_unstable.txt --exclude results/a8_flagged.txt --max-trials 1 \
    --out /tmp/a6_items.csv --summary /tmp/a6_summary.csv
# Partial reference solutions in TerminalWorld.
grep -lis partial data/tasks/terminalworld/*/solution/solve.sh
```

The helper needs the trajectory archives unpacked to `data/traj_drive/jobs/` and `results/a9_trials.csv`
(see `docs/a9-failures.md`).
