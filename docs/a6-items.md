# A6: task difficulty, all-pass / all-fail shares and discrimination

Script: `analysis/a6_items.py` (method in its docstring; tests in `tests/test_a6_items.py`).
Data as of 2026-11-20: E4 and E6 on the synthetic sets, P4's cleaned public TB2 runs and E5 on TB2.

## Setup

- **Models.** The main comparison (`common`) uses the 6 models that have results on all three sets:
  DeepSeek-V3.2, gpt-oss-120b, gpt-oss-20b, Qwen3.5-9B, Qwen3-8B and Nemotron-Terminal-8B. On TB2 the
  first three come from the public runs and the other three from E5. A second TB2 row (`all`) adds the
  three public-only models (GLM-5, Kimi-K2.5, Qwen3-Coder-480B).
- **Tasks.** Exclusions follow `tasks/exclude_analysis.txt` (E7 recommendation 1, revised 2026-11-17)
  and `tasks/tb2_unstable.txt` (the 11 TB2 tasks whose reference solution fails now). That leaves 265
  Nemotron, 91 TerminalWorld and 78 TB2 tasks.
- **Trials.** Nemotron has 1 trial per model and task, TerminalWorld 2, TB2 3 (E5) or about 5 (public).
  "All models fail" is more likely with fewer trials, so the shares are also given with every set cut
  to its first trial (`--max-trials 1`). **Compare sets on the 1-trial numbers.**
- **Discrimination** is the item-rest correlation over models: a task's pass rate against the model's
  mean on the other tasks of the same set. It is undefined when all models have the same rate (for
  example, all fail). With 6 models a single task's value is noisy, so we report distributions and
  shares, with 95% bootstrap CIs over tasks.

## Results (`common`, 6 models)

| | Nemotron | TerminalWorld | TB2 (78) |
| --- | --- | --- | --- |
| Tasks | 265 | 91 | 78 |
| Mean pass rate | 0.30 [0.26, 0.34] | 0.25 [0.20, 0.30] | 0.16 [0.12, 0.21] |
| All models fail, 1 trial | **0.48** [0.42, 0.54] | 0.38 [0.29, 0.48] | **0.50** [0.38, 0.62] |
| All models fail, all trials | 0.48 | 0.31 | 0.35 |
| All models pass, all trials | 0.02 | 0.00 | 0.00 |
| Discrimination defined, all trials | 134 (51%) | 63 (69%) | 51 (65%) |
| Mean discrimination, 1 trial | 0.55 [0.50, 0.60] | 0.42 [0.31, 0.52] | 0.60 [0.51, 0.68] |
| Mean discrimination, all trials | 0.55 [0.50, 0.60] | 0.50 [0.40, 0.59] | 0.69 [0.62, 0.76] |
| Negative discrimination, all trials | 5% | 10% | 0% |

Model order by mean pass rate is the same on Nemotron and TB2 except for gpt-oss-120b and Qwen3.5-9B,
which swap places: DeepSeek-V3.2 is first on all three sets, and Qwen3-8B and gpt-oss-20b are last.

With all 9 models on TB2, the all-fail share drops to 0.36 (1 trial) and mean discrimination is 0.58
(1 trial). More models, and stronger ones, mean fewer tasks that no model solves.

## Findings

1. **Almost no task is too easy; many are too hard for this model set.** At most 2% of tasks are passed
   by every model, but about half are failed by every model in a single trial. All-fail tasks carry no
   ranking information for these models.
2. **At equal trials, Nemotron's all-fail share matches TB2's** (0.48 vs 0.50). The gap in the
   all-trials numbers (0.48 vs 0.35) comes mostly from Nemotron having 1 trial instead of 3–5.
   TerminalWorld has fewer all-fail tasks (0.38).
3. **Where tasks do separate the models, synthetic tasks discriminate somewhat less than TB2.** Mean
   discrimination is 0.55 (Nemotron) and 0.42 (TerminalWorld) against 0.60 (TB2) at 1 trial. The CIs
   overlap for Nemotron. TerminalWorld is lower, and 10% of its tasks have negative discrimination: the
   weaker models pass them more often than the stronger ones. These are A8 candidates.
4. **Nemotron difficulty labels match the results.** Easy tasks: pass rate 0.45, 35% all-fail. Medium
   tasks: pass rate 0.15, 61% all-fail. Across categories the all-fail share runs from 26%
   (`data_processing`) to 61% (`security`). No single category accounts for the all-fail tasks.

## Low-discrimination list for A7

`results/a6_low_disc.txt` (format of `tasks/exclude_analysis.txt`) lists 223 tasks (152 Nemotron, 40
TerminalWorld, 31 TB2). Each has the reason:
- 181 `all models fail`
- 5 `all models pass`
- 37 with discrimination below 0.2 (`disc <value>`)

Removing all-fail or all-pass tasks cannot change a ranking of these 6 models, because every model
scores the same on them. For A7 the informative test is the 37 `disc` entries.

## Caveats

- Qwen3.5-9B ran its E4 tasks on Sail sandboxes, all other models on Modal. Five TerminalWorld tasks
  that errored on Sail were rerun on Modal (`terminalworld__qwen3.5-9b__full-rerun-modal`). It still
  has no reward on 1 of the 91 TerminalWorld tasks: `tw_661946` (`docker compose up failed` on Sail,
  both trials; every other model scores 0 on it).
- Nemotron-Terminal-8B was trained on Nemotron-style data (A4), so it is not a neutral model on the
  Nemotron set. Dropping it is a possible robustness check.
- Missing trials (no reward, for example agent timeouts with no verifier result) are left out, not
  counted as fails (`analysis/load_results.py`).

## Figures

All figures use the `common` models and the first trial per task (`analysis/a6_plots.py`; matplotlib
is not a project dependency, so it runs with `uv run --with matplotlib`).

| File | Shows |
| --- | --- |
| `figures/a6_summary.png` | Mean pass rate, all-fail share and mean discrimination per set, with 95% CIs |
| `figures/a6_discrimination.png` | Discrimination distribution per set, with the number of tasks where it is undefined |
| `figures/a6_difficulty_vs_discrimination.png` | Pass rate against discrimination, one panel per set |
| `figures/a6_nemotron_categories.png` | Nemotron all-fail share by difficulty and category |

## Outputs

| File | Contents |
| --- | --- |
| `results/a6_items.csv` | One row per label, set and task: `p`, shares, `disc`, `ul_diff` and the per-model rates |
| `results/a6_summary.csv` | Per label, set and stratum (Nemotron difficulty and category), with CIs |
| `results/a6_items.trial1.csv`, `results/a6_summary.trial1.csv` | Same, first trial only |
| `results/a6_low_disc.txt` | Low-discrimination list for A7 |

## Reproduce

```bash
FILES="results/e4_deepseek-v3.2.csv results/e4_gpt-oss-120b.csv results/e4_gpt-oss-20b.csv
  results/e4_qwen3.5-9b.csv results/e6_qwen3-8b.csv results/e6_qwen3-8b.rerun2.csv
  results/e6_nemotron-terminal-8b.csv results/e6_nemotron-terminal-8b.rerun2.csv
  results/tb2_public.csv results/e5_tb2.csv results/e5_tb2.rerun2.csv"
EXCL="--exclude tasks/exclude_analysis.txt --exclude tasks/tb2_unstable.txt"
uv run python analysis/a6_items.py $FILES $EXCL --out results/a6_items.csv \
    --summary results/a6_summary.csv --low results/a6_low_disc.txt
uv run python analysis/a6_items.py $FILES $EXCL --max-trials 1 --out results/a6_items.trial1.csv \
    --summary results/a6_summary.trial1.csv
uv run --with matplotlib python analysis/a6_plots.py --out figures
```

Do not pass the per-run `*__deepseek-v3.2__full-*.csv` files: `results/e4_deepseek-v3.2.csv`
already merges them, and loading both counts those trials twice.
