# A3: findings (P4)

Owner: P4. Status: done on branch `p4-a3` (2026-11-24). Raw outputs are
[`a3_spectrum.csv`](a3_spectrum.csv) (the spectrum at equal size) and [`a3_subsets.csv`](a3_subsets.csv)
(Nemotron by difficulty and category, the report's Table 3). The figure is
[`../figures/a3_spectrum.png`](../figures/a3_spectrum.png). A1 and A2 are in [`a1_findings.md`](a1_findings.md)
and [`a2_findings.md`](a2_findings.md).

## Takeaways

1. **Agreement doesn't rise along the spectrum.** With every set cut to 39 tasks against a 39-task
   TB2 half, the median τ is 0.79 for Nemotron, 0.87 for TerminalWorld and 0.86 for TB2 against
   itself. All three intervals overlap, and every difference has an interval that includes 0.
   TerminalWorld beats Nemotron in 65% of draws, so the order is in the expected direction but far
   from clear.
2. **Nemotron's 0.97 in A1 comes partly from its size.** At 39 tasks Nemotron's median falls to 0.79,
   below TerminalWorld's. Its full 258 tasks rank the models as well as TerminalWorld's 91 do. Task for
   task, Nemotron may be a little less informative. A6 (P3) finds that 46% of its tasks are failed by
   every model. But it's cheap to make many of them, and volume makes up for it. This difference is
   not significant here.
3. **Easy and medium tasks agree equally well** (τ = 0.97 and 0.93, both inside the range of random
   sets of the same size).
4. **One category stands out: file operations** (τ = 0.36, vs 0.41–0.97 for random 31-task Nemotron
   sets, p_low = 0.015). It ties Nemotron-Terminal-8B with gpt-oss-120b for first, above DeepSeek-V3.2.
   A4 (P2) finds file operations among the categories where Nemotron training gave the fine-tuned
   model its largest gains (+36 pp), so the category that disagrees most is one where that model is
   inflated. With 10 subsets tested, though, one p_low below 0.05 isn't surprising by chance, so this
   is a lead, not a result.
5. **For the poster:** human grounding doesn't buy better rankings at equal size, and no difficulty
   level or category is reliably better than Nemotron as a whole. The one outlier lines up with
   training inflation.

## Setup

Same models, tasks, exclusions and trial cap as A1 (see [`a1_findings.md`](a1_findings.md), Setup).

| Part | What is compared | Interval |
|---|---|---|
| Spectrum | Each of 10,000 rounds splits TB2's 78 tasks into halves A and B (39 each), and draws 39 tasks from Nemotron and 39 from TerminalWorld. τ against half B for Nemotron, TerminalWorld and half A (the ceiling). The three share half B within a round, so differences are paired | median and middle 95% of rounds |
| Subsets | Each difficulty level and category (from the task id, `<difficulty>__<category>_task_<n>`) against the full TB2 set, on all of its tasks | 95% bootstrap over the subset's tasks, as in A1 |
| Random reference | For each subset size, 10,000 random sets of that size from all of Nemotron. `p_low` is the share at or below the subset's τ | middle 95% of random sets |

Only skill-based Nemotron tasks were run (adapted ones have no environments, `docs/p2-plan.md`), so
the planned skill-based vs adapted comparison is replaced by difficulty and category.

Command (zsh, from the repo root; `F` and `EX` as in A1, without `results/e8_lcb.csv`):

```bash
uv run python analysis/a3_spectrum.py ${=F} ${=EX} --max-trials 3 --out results/a3_spectrum.csv --subsets results/a3_subsets.csv
uv run --with matplotlib python analysis/a3_plots.py
```

## Spectrum at equal size (39 vs 39 tasks)

| Row | τ (median) | middle 95% | share of rounds > 0 |
|---|---|---|---|
| Nemotron vs TB2 half | 0.79 | [0.45, 1.00] | – |
| TerminalWorld vs TB2 half | 0.87 | [0.60, 1.00] | – |
| TB2 half vs TB2 half (ceiling) | 0.86 | [0.73, 1.00] | – |
| Nemotron − ceiling | −0.04 | [−0.41, 0.23] | 0.30 |
| TerminalWorld − ceiling | 0.00 | [−0.18, 0.27] | 0.48 |
| TerminalWorld − Nemotron | +0.11 | [−0.27, 0.47] | 0.65 |

The ceiling is computed the same way as A2's (random 39/39 splits of TB2), from separate draws. Here,
though, every row is the same size, so the caveat in A2 (half-size ceiling vs full-size sets) doesn't
apply.

## Nemotron subsets (Table 3)

| Subset | Tasks | τ with TB2 [95% CI] | Random sets of that size | p_low |
|---|---|---|---|---|
| Easy | 131 | 0.97 [0.55, 0.97] | 0.93 [0.69, 0.97] | 1.00 |
| Medium | 127 | 0.93 [0.69, 0.97] | 0.93 [0.69, 0.97] | 0.58 |
| Software engineering | 31 | 0.97 [0.41, 0.97] | 0.79 [0.41, 0.97] | 1.00 |
| Data querying | 32 | 0.93 [0.55, 0.97] | 0.79 [0.45, 0.97] | 0.93 |
| Debugging | 32 | 0.85 [0.39, 0.93] | 0.79 [0.45, 0.97] | 0.75 |
| Data processing | 34 | 0.83 [0.50, 0.97] | 0.79 [0.45, 0.97] | 0.69 |
| Data science | 33 | 0.79 [0.41, 0.93] | 0.79 [0.41, 0.97] | 0.56 |
| Scientific computing | 32 | 0.79 [0.41, 0.86] | 0.79 [0.45, 0.97] | 0.58 |
| Security | 33 | 0.64 [0.54, 0.93] | 0.79 [0.41, 0.97] | 0.25 |
| **File operations** | 31 | **0.36** [0.14, 0.79] | 0.79 [0.41, 0.97] | **0.015** |

τ cannot exceed 0.97 here because TB2 ties gpt-oss-20b and Qwen3-8B.

![A3 spectrum and subsets](../figures/a3_spectrum.png)

**How to read it.**
- **Left panel:** each set cut to 39 tasks and compared with a 39-task half of TB2. The three
  intervals overlap almost completely.
- **Right panel:** each Nemotron subset against the full TB2 set. The grey band is what a random
  Nemotron set of the same size gives. Only file operations (orange) falls below its band.

**File operations in detail.** Pass rates: gpt-oss-120b 38.7%, Nemotron-Terminal-8B 38.7%,
DeepSeek-V3.2 35.5%, Qwen3.5-9B 29.0%, gpt-oss-20b 19.4%, Qwen3-8B 0%. TB2's order is DeepSeek-V3.2,
Qwen3.5-9B, gpt-oss-120b, Nemotron-Terminal-8B. 16 of the 31 tasks are failed by every model, so only
15 separate the models, and one task is worth 3.2 pp. Each swap rests on one task (vs DeepSeek-V3.2)
or three tasks (vs Qwen3.5-9B).

## Limitations

- **Six models and small subsets.** Each category has 31–34 tasks, of which about half are failed by
  every model, so per-category τ is noisy. The intervals for most rows span 0.4 to 0.97.
- **Many comparisons.** 10 subsets are tested. A Bonferroni threshold would be 0.005, which file
  operations (0.015) doesn't meet.
- **Only one generator, skill-based tasks only.** The spectrum has three points (Nemotron,
  TerminalWorld, TB2), and each differs from the next in more than human grounding (generator, task
  style, size). A3 can't separate those.
