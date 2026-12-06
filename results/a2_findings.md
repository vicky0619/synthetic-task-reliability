# A2: findings (P4)

Owner: P4. Status: done on branch `p4-a2` (2026-11-24). Raw output is
[`a2_baselines.csv`](a2_baselines.csv). The figure is [`../figures/a2_baselines.png`](../figures/a2_baselines.png)
(the report's Fig. 2). A1's results are in [`a1_findings.md`](a1_findings.md).

## Takeaways

1. **The synthetic sets agree with TB2 about as well as TB2 agrees with itself.** Nemotron and
   TerminalWorld both reach τ = 0.97 with TB2. Two random halves of TB2 agree with each other at a
   median τ of 0.86 (95% of splits between 0.73 and 1.00).
2. **That agreement is far from chance.** Only 2 of the 720 possible orderings of the six models agree
   with TB2 this well (p = 0.003). The two are TB2's own order with its tied pair either way round.
3. **A cheap coding benchmark doesn't do it.** E8 (LiveCodeBench, single-turn coding) gets τ = 0.28
   with TB2, which is not distinguishable from a random order (p = 0.29). Its interval [0.07, 0.47]
   doesn't overlap the synthetic sets' [0.60, 1.00].
4. **For the poster:** to rank models for terminal work, the synthetic terminal tasks are as good as
   TB2's own tasks, and a generic coding benchmark is not a substitute.

## Setup

Same models, tasks, exclusions, trial cap and τ as A1 (see [`a1_findings.md`](a1_findings.md), Setup).
The Nemotron and TerminalWorld rows are A1's numbers, computed the same way.

| Baseline | What is compared with TB2's ranking | Interval |
|---|---|---|
| Floor | a random ordering of the 6 models. All 720 orderings are enumerated, so there is no sampling | middle 95% of orderings |
| Proxy | E8: 175 LiveCodeBench v6 problems, 1 attempt each, with the same 6 models | 95% bootstrap over tasks (10,000 resamples, seed 13), as in A1 |
| Sets | Nemotron (258 tasks) and TerminalWorld (91 tasks), from A1 | 95% bootstrap over tasks, as in A1 |
| Ceiling | one random half of TB2's 78 tasks against the other half (39 vs 39), 10,000 splits (seed 13) | middle 95% of splits |

`p_perm` is the share of the 720 orderings that agree with TB2 at least as well as the row does.

Command (zsh, from the repo root):

```bash
F="results/e4_deepseek-v3.2.csv results/e4_gpt-oss-120b.csv results/e4_gpt-oss-20b.csv results/e4_qwen3.5-9b.csv results/e5_tb2.csv results/e5_tb2.rerun2.csv results/e6_qwen3-8b.csv results/e6_qwen3-8b.rerun2.csv results/e6_nemotron-terminal-8b.csv results/e6_nemotron-terminal-8b.rerun2.csv results/tb2_public.csv results/e8_lcb.csv"
EX="--exclude tasks/exclude_analysis.txt --exclude tasks/tb2_unstable.txt"
uv run python analysis/a2_baselines.py ${=F} ${=EX} --max-trials 3 --out results/a2_baselines.csv
uv run --with matplotlib python analysis/a2_plots.py
```

## Results

| Comparison with TB2 | Tasks | τ | 95% interval | p_perm |
|---|---|---|---|---|
| Floor: random order | – | 0.00 | [−0.69, 0.69] | – |
| Proxy: E8 | 175 / 78 | 0.28 | [0.07, 0.47] | 0.292 |
| TerminalWorld | 91 / 78 | **0.97** | [0.60, 1.00] | 0.003 |
| Nemotron | 258 / 78 | **0.97** | [0.60, 1.00] | 0.003 |
| Ceiling: TB2 half vs half | 39 / 39 | 0.86 | [0.73, 1.00] | – |

![A2 baselines](../figures/a2_baselines.png)

**How to read it.** Each row compares one ranking of the six models with TB2's ranking. The point is
τ and the bar its 95% interval. The dashed line is chance. From bottom to top: random orders
(spread widely around 0), E8 (a little above chance), the two task sets (near 1), and TB2 against
itself.

**Where E8 goes wrong.** Ranks on E8 vs TB2 (on TB2, ties share the average rank):

| Model | E8 pass rate | E8 rank | TB2 rank |
|---|---|---|---|
| DeepSeek-V3.2 | 76.6% | 1 | 1 |
| gpt-oss-120b | 69.1% | 2 | 3 |
| gpt-oss-20b | 61.7% | 3 | 5.5 |
| Qwen3-8B | 53.1% | 4 | 5.5 |
| Qwen3.5-9B | 49.1% | 5 | 2 |
| Nemotron-Terminal-8B | 46.9% | 6 | 4 |

Only DeepSeek-V3.2 keeps its place. Qwen3.5-9B (2nd on TB2) and Nemotron-Terminal-8B (4th, tuned on
terminal tasks) drop to the bottom on E8, and the gpt-oss models move up. This is
consistent with single-turn coding skill being a different ability from working in a terminal over
many steps. Six models can't show that directly, though.

## Limitations

- **The ceiling is conservative.** Each TB2 half has 39 tasks, half the full set, so the halves
  disagree more than two full-size task sets would. The synthetic sets are compared with the full
  TB2 set. "At the ceiling" is a fair reading of τ = 0.97 vs a median of 0.86. "Above the ceiling"
  is not.
- **Six models.** As in A1, τ is coarse and the intervals are wide. The floor's spread (±0.69) is
  wide for the same reason.
- **One proxy.** E8 is one coding benchmark run once per problem. A different cheap benchmark could
  do better. The claim is about single-turn coding, not about every cheap benchmark.
- **Qwen3.5-9B on E8.** 83 of its 175 answers hit the 32k-token limit and count as fails. Its E8
  score is mostly a measure of running out of tokens, which pushes it down to 5th.
