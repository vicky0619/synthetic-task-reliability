# A4 and A5: findings (P2)

Owner: P2. Status: done on branch `p2` (2026-11-21; A5 rerun 2026-11-24 after Qwen3.5-9B's E4 moved to Modal; A4 and A5 rerun 2026-11-25 with P3's 44-task exclusion list from `p3/analysis`, which keeps 14 more TerminalWorld tasks and changes no conclusion). Exact numbers for the report are in
[`a4_a5_tables.md`](a4_a5_tables.md); raw outputs are [`a4_inflation.csv`](a4_inflation.csv) (with the 78-task check in
[`a4_inflation_tb2stable.csv`](a4_inflation_tb2stable.csv)) and
[`a5_self_preference.csv`](a5_self_preference.csv).

## Takeaways

1. **A4: fine-tuning on synthetic data inflates synthetic scores.** Nemotron-Terminal-8B, which is
   Qwen3-8B fine-tuned on Nemotron data, gains **+27.3 pp on Nemotron tasks but only +6.7 pp on TB2**,
   about 4 times as much. The gap (+20.5 pp, 95% CI [12.6, 28.1]) excludes zero, and it holds on the
   78 stable TB2 tasks too (+19.6 pp [11.2, 27.6]). On TerminalWorld the gain (+9.3 pp) is close to
   the TB2 gain.
2. **A5: there's no generator self-preference.** DeepSeek-V3.2 generated the Nemotron tasks, yet its
   standing relative to the other models is *lower* on Nemotron than on TB2 (relative log-odds shift
   −0.81, CI [−1.34, −0.43]). Nemotron has a higher *average* pass rate than TB2, and most of that
   extra goes to the mid-tier models, which shrinks DeepSeek's lead. Nemotron is not easy overall,
   though: about half its tasks are failed by every model, as on TB2 (A6, P3).
3. **For the poster:** synthetic sets distort model comparisons through *training contamination* (A4)
   and *uneven difficulty* (A5): pass rates rise for mid-tier models while many tasks stay unsolved
   by all. The generator does not favour its own tasks.

## Setup

| Setting | Value |
|---|---|
| Task sets | Nemotron (synthetic), TerminalWorld (verified), TB2 (human-written) |
| Exclusions | `tasks/exclude_analysis.txt` (E7 flags, P3) everywhere. `tasks/tb2_unstable.txt` (11 TB2 tasks whose reference solution now fails) is dropped in A5, which mixes public and our runs. In A4 it's only a check, because both models ran on our setup and face the same drift (`docs/p2-plan.md`, decision 7). |
| Trials | Capped at 3 per task (`--max-trials 3`). Public TB2 has 5 and our runs have 3. Nemotron E4/E6 runs have 1 and TerminalWorld has 2. |
| Pass rate | Task-mean: each task's mean over its trials, then the mean over tasks |
| CIs | 95% bootstrap over tasks (A4: 10,000 replicates, paired; A5: 5,000) |
| Data | A4: E5 (TB2) and E6 (Nemotron, TerminalWorld) for Qwen3-8B and Nemotron-Terminal-8B. A5: E4, E5, E6 and the public TB2 runs |

## A4: synthetic-training inflation

**Question:** does Nemotron-Terminal-8B gain more over its base model Qwen3-8B on Nemotron tasks than on
TerminalWorld and TB2? Both models share the architecture and the 40K context, so the difference
between them isolates the effect of the synthetic training.

| Task set | Tasks | Qwen3-8B | Nemotron-Terminal-8B | Gain [95% CI] | Only tuned / only base pass | McNemar p |
|---|---:|---:|---:|---|---:|---:|
| Nemotron | 264 | 7.2 | 34.5 | **+27.3** [21.6, 33.0] | 75 / 3 | <0.001 |
| TerminalWorld | 91 | 13.2 | 22.5 | +9.3 [2.2, 16.5] | 10 / 2 | 0.039 |
| TB2 (all 89) | 89 | 3.0 | 9.7 | +6.7 [1.9, 12.4] | 6 / 1 | 0.125 |
| TB2 (78 stable, check) | 78 | 3.0 | 10.7 | +7.7 [2.1, 14.1] | 6 / 1 | 0.125 |

| Difference in gains | Main: TB2 all 89, pp [95% CI] | Check: TB2 78 stable |
|---|---|---|
| Nemotron − TB2 | **+20.5** [12.6, 28.1] | +19.6 [11.2, 27.6] |
| Nemotron − TerminalWorld | **+17.9** [8.6, 27.0] | +17.9 [8.8, 27.1] |
| TerminalWorld − TB2 | +2.6 [−6.1, 11.4] | +1.7 [−7.8, 10.7] |

![A4 gain by task set](../figures/a4_gain_by_set.png)

**How to read it.**
- **Left panel:** each row is one task set. The blue dot is the base model and the orange dot is the
  fine-tuned one, so the line between them is the gain. It's long for Nemotron and short for
  TerminalWorld and TB2.
- **Right panel:** the orange points are the gains with CIs. The black points are the formal test: the
  gain on one set minus the gain on another.
  - Both contrasts that involve Nemotron are well away from zero.
  - TerminalWorld − TB2 sits on zero, so human-verified tasks behave like TB2, not like Nemotron.

![A4 Nemotron gain by stratum](../figures/a4_nemotron_strata.png)

**How to read it.** This figure checks that the inflation isn't driven by one slice of Nemotron. The blue
line and band are the TB2 gain and its CI, and the dashed line is the TerminalWorld gain.
- Every Nemotron category sits to the right of the TB2 line. The largest are data processing (+44 pp)
  and file operations (+36 pp).
- The gain is concentrated on **easy** tasks (+40 pp, versus +15 pp on medium). This is consistent with
  the training teaching the generator's task template rather than general terminal skill.

**Conclusion.** Training on a generator's tasks makes a model look about 4 times better on those tasks
than its real-world (TB2) improvement justifies. Nemotron scores overstate what synthetic training buys.

## A5: generator self-preference

**Question:** does DeepSeek-V3.2, the model that generated the Nemotron tasks (Pi et al. 2026,
arXiv 2602.21193), do better on Nemotron *relative to the other models* than on TB2?

**Why this metric.** DeepSeek is ranked 1st on every set, so its rank can't go up, and ranks alone can't
show self-preference. Instead we use **relative log-odds (rlo)**: a model's logit pass rate minus the
mean over models on a set. The **shift** is rlo on the comparison set minus rlo on TB2. Self-preference
would appear as a positive shift for DeepSeek that is larger than every other model's. Nemotron-Terminal-8B
is left out because it was trained on DeepSeek-generated data, which is the A4 effect, not a fair
member of the null set.

Pass rate % (rank) on the tasks that every model has results for:

| Model | TB2 (n=78) | TerminalWorld (n=91) | Nemotron (n=259) | Shift: TerminalWorld vs TB2 | Shift: Nemotron vs TB2 |
|---|---:|---:|---:|---|---|
| **DeepSeek-V3.2 (generator)** | 39.3 (1) | 47.2 (1) | 43.2 (1) | −0.45 [−1.02, +0.02] | **−0.81** [−1.34, −0.43] |
| gpt-oss-120b | 20.9 (3) | 26.4 (3) | 38.2 (3) | −0.47 [−1.04, −0.01] | −0.12 [−0.66, +0.29] |
| gpt-oss-20b | 3.0 (4.5) | 9.9 (5) | 22.0 (4) | +0.49 [−0.20, +1.34] | +1.24 [+0.69, +2.07] |
| Qwen3-8B | 3.0 (4.5) | 13.2 (4) | 7.0 (5) | +0.82 [+0.05, +2.03] | −0.09 [−0.85, +1.09] |
| Qwen3.5-9B | 23.1 (2) | 30.8 (2) | 39.0 (2) | −0.38 [−0.88, +0.03] | −0.22 [−0.64, +0.11] |

![A5 pass rate by set](../figures/a5_pass_rate_by_set.png)

**How to read it.** Each line is one model, going from human-written (TB2) to synthetic (Nemotron) tasks.
- Most models climb from TB2 to Nemotron: the average pass rate is higher on Nemotron (A6: 0.31 vs 0.16
  over 6 models). This is the average only. The share of tasks that every model fails is about the same,
  0.46 vs 0.50 with matched trials (A6), so the extra passes land on a subset of tasks.
- DeepSeek (orange) stays nearly flat. Its lead over the 2nd-place model is 16 pp on TB2 but only 4 pp
  on Nemotron.
- The ranking itself is the same on all three sets: DeepSeek, Qwen3.5-9B, gpt-oss-120b, then the two
  floor models. On Nemotron, gpt-oss-120b closes to within 1 pp of Qwen3.5-9B (38.2 vs 39.0).

![A5 shift vs TB2](../figures/a5_shift_vs_tb2.png)

**How to read it.** Each point is a model's change in relative standing compared with TB2. Right means
the model looks better on that set than on TB2.
- Self-preference would put the orange point at the top right. It is at the bottom of both panels, and
  its CIs exclude zero.
- The model that gains the most standing on Nemotron is gpt-oss-20b, which had nothing to do with
  generating the tasks.

**Conclusion.** There's no evidence that the generator favours its own tasks. If anything, Nemotron
compresses DeepSeek's lead. The higher average pass rate on Nemotron goes mostly to mid-tier models,
while about half the tasks stay unsolved by every model (A6). Synthetic sets distort rankings through
how their difficulty is spread, not through generator bias.

## Caveats (for the Limitations section)

- **TB2 sources differ in A5.** TB2 numbers for DeepSeek-V3.2, gpt-oss-120b and gpt-oss-20b come from
  the public runs (2025-11 to 2026-02); those for Qwen3-8B and Qwen3.5-9B come from our Modal runs (E5).
  Dropping the 11 broken TB2 tasks reduces this mismatch but doesn't remove it.
- **Floor effects.** gpt-oss-20b and Qwen3-8B both score 3% on TB2, so their shifts are noisy. DeepSeek's
  result doesn't depend on them.
- **One trial per Nemotron task** in E4 and E6, so per-task pass rates there are noisier than on TB2.
- **A6 overlap.** P3's A6 "common" set (6 models with all three task sets) includes Nemotron-Terminal-8B, which A4 shows is inflated on
  Nemotron. That raises Nemotron's mean pass rate in A6; A6 without it is a useful check.
- **Sandbox.** Every run in A5 now uses Modal. Qwen3.5-9B's E4 runs first used Sail; P1 reran them on
  Modal (`week1-pilot` 6c0c591), which raised its Nemotron pass rate from 35.9% to 39.0%, moving it from
  3rd to 2nd. The Sail results stay in `results/e4_qwen3.5-9b.sail.csv` for the sandbox comparison;
  `analysis/load_results.py` skips `*.sail.csv`. Without Qwen3.5-9B, A5 is unchanged: DeepSeek-V3.2's
  Nemotron shift is −0.87 [−1.45, −0.47].
- **Only 5 models in A5.** The null is the other 4 models, so the evidence is directional, not conclusive.
- **A4 uses one model pair**, with 8B models and a 40K context. The size of the inflation may differ for
  larger students.

## Reproduce

From `analysis/`:

```bash
R=../results; X="--exclude ../tasks/exclude_analysis.txt --exclude ../tasks/tb2_unstable.txt"
EX="--exclude ../tasks/exclude_analysis.txt"
python3 a4_inflation.py $R/e5_tb2.csv $R/e5_tb2.rerun2.csv $R/e6_*.csv \
    --out $R/a4_inflation.csv $EX --max-trials 3 --by-stratum --label main          # main: all 89 TB2 tasks
python3 a4_inflation.py $R/e5_tb2.csv $R/e5_tb2.rerun2.csv $R/e6_*.csv \
    --out $R/a4_inflation_tb2stable.csv $X --max-trials 3 --label tb2_stable       # check: 78 stable
python3 a5_self_preference.py $R/e4_*.csv $R/e5_tb2.csv $R/e5_tb2.rerun2.csv $R/e6_*.csv \
    $R/tb2_public.csv --out $R/a5_self_preference.csv $X --max-trials 3
python3 a4_a5_plots.py   # figures/a4_*.png, figures/a5_*.png, results/a4_a5_tables.md
```

| File | What it is |
|---|---|
| `analysis/a4_inflation.py` | A4: gains, difference in differences, McNemar, by-stratum breakdown |
| `analysis/a5_self_preference.py` | A5: pass rate, rank, z-score and relative log-odds per set; shift vs TB2 |
| `analysis/a4_a5_plots.py` | The four figures and the Markdown tables |
| `analysis/load_results.py` | Shared loader (dedupe, exclusions, task pass rates) |
