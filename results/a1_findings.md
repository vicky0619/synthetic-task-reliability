# A1: findings (P4)

Owner: P4. Status: done on branch `p4-a1` (2026-11-24). Raw outputs are
[`a1_rank_agreement.csv`](a1_rank_agreement.csv) (agreement per pair of task sets) and
[`a1_model_scores.csv`](a1_model_scores.csv) (each model's score and rank per set). The figure is
[`../figures/a1_ranking.png`](../figures/a1_ranking.png).

## Takeaways

1. **The synthetic sets rank the six models almost exactly like TB2.** Nemotron vs TB2 and
   TerminalWorld vs TB2 both give **Kendall's τ = 0.97**. Neither pair has a single model pair in
   the opposite order. The only reason τ is below 1 is that gpt-oss-20b and Qwen3-8B tie on TB2
   (both 3.0%).
2. **The one disagreement is at the bottom, between two models TB2 can't tell apart.** Nemotron vs
   TerminalWorld gives τ = 0.87, which is one swapped pair out of 15. On Nemotron, gpt-oss-20b is
   well ahead of Qwen3-8B (22.1% vs 7.0%, +15.1 pp). On TerminalWorld, Qwen3-8B is slightly ahead
   (13.2% vs 9.9%, −3.3 pp, with overlapping CIs). On TB2 they tie.
3. **Agreement on order, not on level.** All six models score higher on Nemotron than on TB2 (from
   +4 pp for DeepSeek-V3.2 and Qwen3-8B up to +24 pp for Nemotron-Terminal-8B), so the synthetic scores can't be
   read as TB2 scores. They do put the models in the same order.
4. **For the poster:** with six models, the synthetic task sets reproduce the human-written
   benchmark's ranking. The confidence intervals are wide (lower bound 0.60) because six models
   give only 15 pairs to compare. A2 sets these numbers against a floor (random rankings and a cheap
   coding benchmark, E8) and a ceiling (TB2 against itself).

## Setup

| Setting | Value |
|---|---|
| Models | DeepSeek-V3.2, gpt-oss-120b, gpt-oss-20b, Qwen3.5-9B, Qwen3-8B, Nemotron-Terminal-8B (all six on every set) |
| Data | Nemotron and TerminalWorld: E4 and E6 (with the `rerun2` files). TB2: E5 (with `rerun2`) and the public Terminus-2 runs (`results/tb2_public.csv`) |
| Exclusions | `tasks/exclude_analysis.txt` (44 entries, P3's version from `p3/analysis`) everywhere, and `tasks/tb2_unstable.txt` (11 TB2 tasks), because TB2 mixes public runs with ours |
| Tasks | Only tasks every model has a result for: Nemotron 258, TerminalWorld 91, TB2 78. That drops 7 Nemotron tasks where a setup error left a model with no result (5 of them gpt-oss-120b), so A6 (P3), which keeps a task if any model has a result, has 265. A5 uses the same rule as A1 (258) |
| Trials | Capped at 3 per task (`--max-trials 3`) |
| Score | Task-mean pass rate: the mean over each task's trials, then the mean over tasks |
| Agreement | Kendall's τ-b (handles ties) and Spearman's ρ between the two sets' model rankings |
| CIs | 95% percentile bootstrap over tasks (10,000 resamples, seed 13). Each set's tasks are resampled on their own, and τ is recomputed |

Command (zsh, from the repo root):

```bash
F="results/e4_deepseek-v3.2.csv results/e4_gpt-oss-120b.csv results/e4_gpt-oss-20b.csv results/e4_qwen3.5-9b.csv results/e5_tb2.csv results/e5_tb2.rerun2.csv results/e6_qwen3-8b.csv results/e6_qwen3-8b.rerun2.csv results/e6_nemotron-terminal-8b.csv results/e6_nemotron-terminal-8b.rerun2.csv results/tb2_public.csv"
EX="--exclude tasks/exclude_analysis.txt --exclude tasks/tb2_unstable.txt"
uv run python analysis/a1_rank_agreement.py ${=F} ${=EX} --max-trials 3 --label main --out results/a1_rank_agreement.csv --scores results/a1_model_scores.csv
uv run --with matplotlib python analysis/a1_plots.py
```

## Model scores and ranks

Task-mean pass rate in %, with 95% CI, and the rank in brackets.

| Model | TB2 (n=78) | TerminalWorld (n=91) | Nemotron (n=258) |
|---|---|---|---|
| DeepSeek-V3.2 | 39.3 [29.9, 48.7] (1) | 47.3 [37.9, 56.6] (1) | 43.4 [37.2, 49.6] (1) |
| Qwen3.5-9B | 23.1 [15.0, 31.6] (2) | 30.8 [23.1, 39.0] (2) | 39.1 [33.3, 45.3] (2) |
| gpt-oss-120b | 20.9 [14.1, 28.6] (3) | 26.4 [18.1, 35.2] (3) | 38.4 [32.6, 44.2] (3) |
| Nemotron-Terminal-8B | 10.7 [5.1, 17.5] (4) | 22.5 [15.4, 30.8] (4) | 34.9 [29.1, 40.7] (4) |
| gpt-oss-20b | 3.0 [0.9, 5.6] (5.5) | 9.9 [4.9, 15.4] (6) | 22.1 [17.1, 27.1] (5) |
| Qwen3-8B | 3.0 [0.4, 6.8] (5.5) | 13.2 [7.7, 19.2] (5) | 7.0 [4.3, 10.1] (6) |

## Ranking agreement

| Pair | Tasks | τ [95% CI] | ρ | Pairs in opposite order |
|---|---|---|---|---|
| Nemotron vs TB2 | 258 / 78 | **0.97** [0.60, 1.00] | 0.99 | none (1 tie on TB2) |
| TerminalWorld vs TB2 | 91 / 78 | **0.97** [0.60, 1.00] | 0.99 | none (1 tie on TB2) |
| Nemotron vs TerminalWorld | 258 / 91 | 0.87 [0.60, 1.00] | 0.94 | gpt-oss-20b vs Qwen3-8B |

![A1 ranking agreement](../figures/a1_ranking.png)

**How to read it.**
- **Left panel:** each line is one model's score on TB2, TerminalWorld and Nemotron. Two lines
  crossing between two sets means those sets order the pair differently. The only crossing is
  gpt-oss-20b (blue) and Qwen3-8B (orange), between TerminalWorld and Nemotron. Every grey line keeps
  its place.
- **Right panel:** τ for each pair of sets with its bootstrap CI. 1 means the same order.

**Why the CIs are wide and look identical.** With six models there are only 15 model pairs, so τ can
take only a few values. One swapped pair gives 0.87, and three give 0.60. The CI's lower bound of
0.60 means that in the worst 2.5% of resamples, up to three pairs flip. In practice these are the
close pairs: gpt-oss-20b vs Qwen3-8B, and Qwen3.5-9B vs gpt-oss-120b on Nemotron (39.1 vs 38.4).
More models, not more tasks, would narrow these intervals.

## Decisions

- **Kept:** every model on every set, with no subsets. A3 (spectrum and Nemotron subsets) and A7
  (removing low-discrimination or sandbox-flagged tasks) build on this run.
- **Dropped:** the earlier check without Qwen3.5-9B. That check existed because Qwen3.5-9B ran on a
  different setup. All runs are on Modal now, so it no longer tests anything.
- **Not removed here:** the 5 TerminalWorld tasks in `tasks/flag_sandbox.txt` (P3). They stay in
  the analysis, as that file says, and A7 tests removing them.

## Limitations

- **Six models.** τ is coarse and its CIs are wide, so the run can't distinguish "almost the same
  order" from "the same order". A2's baselines are what make 0.97 meaningful.
- **Order, not level.** Agreement on rank says nothing about whether the gaps between models are the
  same size. Every model scores higher on Nemotron than on TB2, mid-tier models most (see A5).
- **Different sources for TB2.** TB2 combines public runs with ours. Dropping the 11 unstable tasks
  removes the known drift, but not any other difference between the two setups.
