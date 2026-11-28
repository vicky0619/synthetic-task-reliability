# A9: failure modes

Script: `analysis/a9_failures.py` (method in its docstring; tests in `tests/test_a9_failures.py`).
Figure: `analysis/a9_plots.py`. Data as of 2026-11-26.

## Setup

- **Our runs** (E4, E5, E6): every trial's Harbor `result.json`, from the trajectory archives in the
  shared Drive folder plus P3's local DeepSeek-V3.2 TerminalWorld job. The outcome comes from the reward
  and the exception type.
- **Public TB2** (DeepSeek-V3.2, gpt-oss-120b, gpt-oss-20b): the HF dataset
  `yoonholee/terminalbench-trajectories`, Terminus-2 rows, deduplicated on `trial_name`. It has no
  exception field, so timeouts and step limits are inferred (see "Checks").
- **Tasks**: the same exclusions as A6 (`tasks/exclude_analysis.txt`, `tasks/tb2_unstable.txt`).
- **Qwen3.5-9B on the synthetic sets:** the full Modal rerun (`*__qwen3.5-9b__full-modal`), plus
  `terminalworld__qwen3.5-9b__full-rerun-modal` for the 5 TerminalWorld tasks the full run lacks
  (`tw_100459`, `tw_177860`, `tw_20074`, `tw_488034`, `tw_99185`). Its earlier Sail runs are not used.

## Outcomes

| Outcome | Meaning |
| --- | --- |
| Pass | Reward 1 |
| Wrong output | Reward 0, and the agent stopped on its own: it said it was done, but the tests fail |
| Timeout | Reward 0, the agent hit the task's time limit; the tests ran on whatever state it left |
| Step limit | Reward 0, the agent used up its steps. Only the public 2025-11-01 runs had a cap (200 steps, `docs/e1-settings.md`); our runs have none |
| No score | No reward: environment errors, infrastructure errors, or a timeout with no verifier result |

## Results

Share of trials, and the timeout share of failed trials (wrong output + timeout + step limit).

| Set | Model | Trials | Pass | Wrong output | Timeout | Step limit | No score | Timeout share of failures |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nemotron | deepseek-v3.2 | 265 | 43% | 49% | 8% | – | – | **13%** |
| Nemotron | gpt-oss-120b | 265 | 38% | 60% | 0% | – | 2% | **1%** |
| Nemotron | gpt-oss-20b | 265 | 22% | 77% | 1% | – | <1% | **1%** |
| Nemotron | nemotron-terminal-8b | 265 | 34% | 20% | 45% | – | <1% | **69%** |
| Nemotron | qwen3-8b | 265 | 7% | 55% | 37% | – | – | **40%** |
| Nemotron | qwen3.5-9b | 265 | 38% | 45% | 16% | – | <1% | **27%** |
| TerminalWorld | deepseek-v3.2 | 182 | 47% | 43% | 10% | – | – | **19%** |
| TerminalWorld | gpt-oss-120b | 182 | 26% | 68% | 5% | – | – | **7%** |
| TerminalWorld | gpt-oss-20b | 182 | 10% | 87% | 3% | – | – | **4%** |
| TerminalWorld | nemotron-terminal-8b | 182 | 23% | 23% | 54% | – | – | **70%** |
| TerminalWorld | qwen3-8b | 182 | 13% | 68% | 19% | – | – | **22%** |
| TerminalWorld | qwen3.5-9b | 182 | 31% | 47% | 22% | – | – | **32%** |
| TB2 | deepseek-v3.2 (public) | 390 | 40% | 43% | 17% | – | – | **28%** |
| TB2 | gpt-oss-120b (public) | 403 | 19% | 71% | 10% | – | – | **12%** |
| TB2 | gpt-oss-20b (public) | 406 | 3% | 81% | 4% | 11% | – | **5%** |
| TB2 | qwen3.5-9b | 234 | 23% | 22% | 55% | – | – | **71%** |
| TB2 | nemotron-terminal-8b | 234 | 11% | 6% | 83% | – | <1% | **94%** |
| TB2 | qwen3-8b | 234 | 3% | 64% | 32% | – | 1% | **33%** |

![A9 outcomes](../figures/a9_outcomes.png)

## Findings

1. **How a model fails depends on the model more than on the task set.** DeepSeek-V3.2 and the two
   gpt-oss models mostly fail with a wrong output: 81–99% of their failures on the synthetic sets. The
   Qwen-family 8–9B models fail by timeout far more often: Nemotron-Terminal-8B 69–70% of failures on
   the synthetic sets and 94% on TB2, Qwen3.5-9B 27–32% and 71%, Qwen3-8B 22–40% and 33%.
2. **For the same model, timeouts are a smaller share of failures on the synthetic sets than on TB2.**
   DeepSeek-V3.2: 13% (Nemotron) and 19% (TerminalWorld) against 28% (public TB2). gpt-oss-120b: 1% and
   7% against 12%. Nemotron-Terminal-8B: 69–70% against 94%. Qwen3.5-9B: 27% and 32% against 71%. The
   exception is Qwen3-8B on Nemotron (40%
   against 33%). Synthetic tasks fail more often because the agent finishes with a wrong answer, and less
   often because it runs out of time. One reading is that the synthetic tasks need shorter runs. For
   the API models the public TB2 runs used another inference provider, so their comparison is
   suggestive only; the 8–9B models ran on the same serving on all three sets.
3. **The 8B models' timeouts are mostly slow serving, not long agent loops.** Every model writes about
   1,000 output tokens per step. What differs is the generation speed (median over trials):

   | Model | Served on | Output tokens per second | Seconds per step |
   | --- | --- | ---: | ---: |
   | gpt-oss-120b | Fireworks | about 130 | 6–8 |
   | gpt-oss-20b | Babel vLLM | about 55 | 14–17 |
   | DeepSeek-V3.2 | Fireworks | about 40 | 20–29 |
   | Qwen3.5-9B | Babel vLLM | 25–30 | 12–26 |
   | Qwen3-8B | Babel vLLM | 20–25 | 50–63 |
   | Nemotron-Terminal-8B | Babel vLLM | 13–20 | 58–105 |

   Nemotron-Terminal-8B's timed-out trials stop after a median of 8–12 steps. A 900-second limit at about
   100 seconds per step leaves room for about 9 steps. gpt-oss-20b also ran on Babel but is a
   mixture-of-experts model with far fewer active parameters, and it rarely times out; so the slowness is
   specific to how the dense 8–9B models were served (GPU type or how many trials shared a server were
   not checked). This lowers the 8B models' absolute pass rates (relevant to E5/E6 and A4), and possibly
   more on TB2, where Nemotron-Terminal-8B is slowest per step.
4. **The public gpt-oss-20b runs lose 11% of trials to the 200-step cap**, which our runs do not have.
   Its public pass rate is 3%, so the effect on comparisons is small.
5. **Unscored trials are rare on the analysed tasks** (at most 2% per model and set). Environment
   failures sit on the excluded tasks: 89 trials on the 9 excluded TerminalWorld tasks (no tmux, invalid
   compose file, image build, agent setup timeout). Infrastructure failures (322 attempts: Modal spend
   limit 255, DNS errors 47, sandbox shut down 19, lost stream 1) were all rerun, except one on an excluded
   task. So infrastructure problems do not bias the results.

## Checks

- **Same trials as the result CSVs.** For every model and set, the scored trials and passes here match
  the result CSVs exactly (15 pairs of ours, 3 public models), after the same exclusions.
- **Timeout rule for the public data.** A public trial counts as a timeout if its duration is at least
  the task's agent timeout (`task.toml`). On our E5 trials, where the exception is known, this rule finds
  all 501 timeouts and wrongly flags 8 of the 297 others (3%). Public timeouts may therefore be slightly
  overcounted.
- **Step limit rule.** At least 200 agent steps, applied only to models whose longest trial has exactly
  200 steps (the capped runs). Only public gpt-oss-20b qualifies.

## Caveats

- "Wrong output" covers several things: a wrong answer, a partial solution, or giving up early. Telling
  them apart needs reading the trajectories, which is A8's job for selected tasks.
- The public runs used other inference providers (DeepSeek API, Together AI), so their speed, and with it
  their timeout share, is not the same as ours.

## Outputs

| File | Contents |
| --- | --- |
| `results/a9_trials.csv` | One row per trial: outcome, exception, duration, timeout, steps, mean response time |
| `results/a9_summary.csv` | Per source, model and set: counts and shares per outcome, and the shares of failures |
| `figures/a9_outcomes.png` | Outcome shares per model, one panel per set |

## Reproduce

The trajectory archives (Drive folder) unpack to `data/traj_drive/jobs/`; the public data downloads to
`data/public_tb2/` (both gitignored).

```bash
hf download yoonholee/terminalbench-trajectories --repo-type dataset --local-dir data/public_tb2
uv run --with pyarrow python analysis/a9_failures.py data/traj_drive/jobs jobs \
    --public data/public_tb2/data --tb2-tasks ~/.cache/harbor/tasks \
    --exclude tasks/exclude_analysis.txt --exclude tasks/tb2_unstable.txt \
    --out results/a9_trials.csv --summary results/a9_summary.csv
uv run --with matplotlib python analysis/a9_plots.py --out figures
```

TB2 timeouts come from the TB2 tasks in Harbor's cache (`~/.cache/harbor/tasks`), which any TB2 run fills.
