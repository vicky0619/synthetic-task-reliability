# Sandbox check: Qwen3.5-9B on TB2, Sail vs Modal

**Not part of the main results.** This folder sits below `results/` so that globs such as `results/e5_*.csv`
and `load_rows(["results/"])` don't pick it up.

## Why it exists

Qwen3.5-9B's synthetic-set runs (E4, P1) first used Sail, except 10 TerminalWorld trials, while its TB2 runs
(E5, P2) used Modal, so any comparison of the model *across* task sets also switched sandbox. **Resolved
2026-11-22:** P1 reran E4 on Modal (`week1-pilot` 6c0c591), so the main results are now all Modal. This check
stays as evidence of how much the sandbox alone moves a pass rate.

Two P2 rounds give a paired estimate of the sandbox effect:
- `rerun1` (2026-11-17) ran Qwen3.5-9B's 127 TB2 gap trials on Sail. It was discarded from the main results
  (Modal only).
- `rerun2` (2026-11-18) ran the same 127 trials on Modal; these are in `results/e5_tb2.rerun2.csv`.

The gaps came from Modal's spend limit (`ResourceExhaustedError`), not from task difficulty, so the set of
tasks is not chosen by how hard they are.

## Files

| File | Contents |
| --- | --- |
| `q35_tb2_sail_rerun1.csv` | `rerun1` on Sail: 124 scored trials on 87 tasks (collector format) |
| `q35_tb2_sail_rerun1.errors.csv` | 3 trials with no reward: `qemu-startup` and `qemu-alpine-ssh` (`ImageBuildError`; Sail can't build them, both in `tasks/tb2_unstable.txt`) |

Compare with the `qwen3.5-9b` rows of `results/e5_tb2.rerun2.csv` (Modal).

## Result (2026-11-21)

Task-mean pass rate on the tasks scored on both sandboxes; 95% bootstrap CI over tasks (5,000 replicates):

| Tasks | Sail | Modal | Modal − Sail [95% CI] | Tasks Modal better / Sail better |
| --- | ---: | ---: | --- | ---: |
| All shared (87) | 17.8% | 22.2% | +4.4 pp [−1.9, +10.9] | 9 / 4 |
| Stable only (78) | 19.2% | 23.5% | +4.3 pp [−2.8, +11.3] | 8 / 4 |

Sail trials also ran longer: 26.4 min on average, against about 19 min for Modal in the E5 first pass.

**Reading:** Sail looks about 4 pp lower for this model, but the CI includes zero. The effect matters only
where two models are closer than that. Qwen3.5-9B and gpt-oss-120b are about 2 pp apart on every set, so
A1/A3 should also be checked without Qwen3.5-9B. A5 has been: without it, DeepSeek-V3.2's Nemotron shift
is −0.87 [−1.45, −0.47], against −0.78 with it, so the conclusion holds.

## Reproduce

```bash
uv run python scripts/collect_results.py jobs/tb2__qwen3.5-9b__full-rerun1-n{1,2,3} --environment sail \
  --out results/sandbox_check/q35_tb2_sail_rerun1.csv
```

Then compare per task with the `qwen3.5-9b` rows of `results/e5_tb2.rerun2.csv`: the mean over trials for
each task, then the mean over the tasks both files share.
