# A7: findings (P4)

Owner: P4. Status: done on branch `p4-a7` (2026-11-28). Raw output is
[`a7_sensitivity.csv`](a7_sensitivity.csv). The figure is [`../figures/a7_sensitivity.png`](../figures/a7_sensitivity.png)
(for the report's Fig. 4, with P3's A6 panel). Inputs: A8's [`a8_flagged.txt`](a8_flagged.txt) (see
`docs/a8-review.md`), [`../tasks/flag_sandbox.txt`](../tasks/flag_sandbox.txt), and the low-discrimination
entries of A6's [`a6_low_disc.txt`](a6_low_disc.txt) (see `docs/a6-items.md`).

## Takeaways

1. **At full size there is nothing for a filter to correct.** Both synthetic sets already order the six
   models exactly like TB2 (A1: no swapped pair; τ = 0.966 is the maximum, because TB2 ties two models).
   Dropping any of the lists leaves that unchanged.
2. **Defects distort individual tasks, but they are too few to move a whole set.** A8 (P3) shows that 5
   of the 6 tasks where weaker models beat stronger ones have a defect, and that dropping the flagged
   tasks raises mean discrimination (Nemotron 0.55 → 0.57, TerminalWorld 0.44 → 0.49). At the set level,
   though, dropping them does no better than dropping as many random tasks: 48–51% of rounds at equal
   size.
3. **Dropping low-discrimination tasks barely helps.** With A6's 15 Nemotron low-discrimination tasks
   dropped, Nemotron does better than a random drop in 60% of rounds (median τ 0.83 vs 0.79 at 39 tasks).
   For TerminalWorld's 16 the share is 49%. Neither is clearly above 50%.
4. **For the poster:** the defects P3 found are real, but at the sizes we ran they don't change which
   model looks best. Neither does filtering out low-discrimination tasks.

## Setup

Same models, tasks, exclusions and trial cap as A1 (see [`a1_findings.md`](a1_findings.md), Setup). Each
list is dropped from Nemotron and from TerminalWorld. TB2, the reference, is left as it is.

| List | Nemotron | TerminalWorld | What it is |
|---|---|---|---|
| `a8` | 4 | 11 | defective tasks found by hand in A8 (P3 read 20 suspicious tasks; one reviewer) |
| `sandbox` | – | 5 | tasks the Modal sandbox blocks (E7, section 4b) |
| `a6` | 15 | 16 | A6 tasks with discrimination below 0.2 (the `disc` entries of `a6_low_disc.txt`) |

As `docs/a6-items.md` says, A6's list also holds 183 tasks that every model fails or passes. They
can't change a ranking, because every model scores the same on them, so A7 tests only the `disc`
entries. TB2's 4 `disc` entries aren't dropped.

Because the full-set τ already sits at its maximum, A7 also measures at equal size:

| Measure | How | Compared with |
|---|---|---|
| Full | τ with the full TB2 set after the drop | 10,000 random drops of the same size. `p_full` is the share at or above the list's τ |
| Equal size | as in A3: each of 10,000 rounds splits TB2 into halves, draws 39 tasks from the set without the list and 39 from the set without a random drop of the same size, and scores both against the same TB2 half | `share_better` is the share of rounds where the list drop gives the higher τ (ties count half; 50% = no better than random) |

Command (zsh, from the repo root; `F` and `EX` as in A1, without `results/e8_lcb.csv`):

```bash
uv run python analysis/a7_sensitivity.py ${=F} ${=EX} --max-trials 3 --out results/a7_sensitivity.csv
uv run --with matplotlib python analysis/a7_plots.py
```

## Results

| Set | Dropped | Tasks dropped / kept | Full τ (random drop) | Equal-size τ [middle 95%] | Random drop | Beats random |
|---|---|---|---|---|---|---|
| Nemotron | nothing | 0 / 258 | 0.966 | 0.79 [0.41, 1.00] | – | – |
| Nemotron | A8 defective | 4 / 254 | 0.966 (0.966) | 0.79 [0.45, 1.00] | 0.79 | 51% |
| Nemotron | A6 low discrimination | 15 / 243 | 0.966 (0.966) | 0.83 [0.55, 1.00] | 0.79 | 60% |
| TerminalWorld | nothing | 0 / 91 | 0.966 | 0.87 [0.60, 1.00] | – | – |
| TerminalWorld | A8 defective | 11 / 80 | 0.966 (0.966) | 0.87 [0.60, 1.00] | 0.87 | 48% |
| TerminalWorld | sandbox-blocked | 5 / 86 | 0.966 (0.966) | 0.87 [0.60, 1.00] | 0.87 | 50% |
| TerminalWorld | A6 low discrimination | 16 / 75 | 0.966 (0.966) | 0.87 [0.60, 1.00] | 0.87 | 49% |

![A7 sensitivity](../figures/a7_sensitivity.png)

**How to read it.** In each panel, a row is one list. Blue is τ after dropping the list and grey is
after dropping as many random tasks, both at 39 tasks against a TB2 half. The percentage on the right is
how often blue beats grey.

## Limitations

- **Little power, especially for Nemotron's A8 list.** The lists are small next to the sets. A
  39-task Nemotron sample holds on average 0.6 of the 4 A8 tasks, so dropping them can hardly change
  it. 51% means the test can't see an effect, not that there is none. TerminalWorld is better placed
  (about 4.7 of the 11 A8 tasks per sample) but still weak. The task-level evidence that defects
  distort is in A8.
- **The full-set τ is at its maximum,** so A7 can't show a gain there. It can only show that nothing is
  lost.
- **A6's list is partly circular.** A6 chose its tasks from these six models' results on the synthetic
  sets (not on TB2). The A8 and sandbox lists were judged by hand, without the scores.
- **A8 is a sample, not an audit.** P3 read 20 tasks chosen because they looked suspicious, and one
  person reviewed them (the planned second check is still open). Other defective tasks are still in,
  including some of the all-fail tasks (A8 finds 7 of 10 reviewed all-fail tasks defective).
- **Six models,** as in A1–A3: the intervals are wide and the medians move in steps of about 0.04–0.07.
