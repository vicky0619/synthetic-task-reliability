# E2: calibrate our TB2 runs against the public data

Goal: check that our setup (Harbor 0.25.0, Terminus-2, Modal sandboxes, our inference provider) gives the same
TB2 pass rates as the public runs in `yoonholee/terminalbench-trajectories`. If it does, our runs on the
synthetic sets can be compared with public TB2 results for the same models.

## Model

`gpt-oss-120b` on Fireworks serverless (`fireworks_ai/accounts/fireworks/models/gpt-oss-120b`).
It is the only model with public TB2 data that Fireworks or Sail serve without a dedicated deployment
(checked 2026-11-14). Public run: `openai/gpt-oss-120b@together_ai`, 2025-11-01, 463 trials after removing
duplicate rows, overall pass rate 19.2%.

Settings that match that public run (see `docs/e1-settings.md`): temperature 0.7, `max_turns: 200`,
each task's own timeout. Known difference: the 2025-11-01 run used a prompt template that differs by one line.

## Tasks

`tasks/e2_tb2.txt`: 15 TB2 tasks, 3 trials each (45 trials). Tasks whose public median trial time is over
30 minutes are left out to keep cost down. From the rest, 10 tasks with a public pass rate above 0 and
5 with a public pass rate of 0 are drawn with `random_state=13`. Public pass rate on these 15 tasks: 23.8%
(80 trials).

Job configs: `configs/jobs/tb2__gpt-oss-120b__e2-smoke.yaml` (1 task, 1 trial) and
`configs/jobs/tb2__gpt-oss-120b__e2.yaml`.

Harbor 0.25.0 reads the Fireworks key from `FIREWORKS_AI_API_KEY` (`harbor/agents/agent_auth_resolution.py`),
not `FIREWORKS_API_KEY`. With only `FIREWORKS_API_KEY` set, every call fails with "The API key you provided
is invalid". `.env.example` now uses `FIREWORKS_AI_API_KEY`. Run with:

```bash
set -a; . ./.env; set +a
uv run harbor run -c configs/jobs/tb2__gpt-oss-120b__e2.yaml
```

## Results (run 2026-11-14)

45 of 45 trials finished, 8 of them by the task's own agent timeout (`AgentTimeoutError`, counted as
fails, as in the public data). Wall time 1 h 24 min with 8 concurrent trials. Total agent cost $0.92.

| Task | Ours (3 trials) | Public (5–6 trials) |
| --- | --- | --- |
| bn-fit-modify | 0.00 | 0.00 |
| build-pmars | 0.67 | 0.50 |
| chess-best-move | 0.00 | 0.00 |
| count-dataset-tokens | 0.00 | 0.17 |
| crack-7z-hash | 0.00 | 0.17 |
| large-scale-text-editing | 0.33 | 0.20 |
| largest-eigenval | 0.00 | 0.00 |
| merge-diff-arc-agi-task | 0.33 | 0.20 |
| path-tracing-reverse | 0.00 | 0.20 |
| prove-plus-comm | 1.00 | 0.80 |
| rstan-to-pystan | 0.33 | 0.20 |
| sam-cell-seg | 0.00 | 0.00 |
| sqlite-with-gcov | 1.00 | 0.60 |
| torch-pipeline-parallelism | 0.00 | 0.00 |
| winning-avg-corewars | 0.33 | 0.60 |

- Per-task mean pass rate: ours 26.7%, public 24.2%, difference +2.4 points, bootstrap 95% CI over
  tasks [-6.0, +11.1] (5,000 resamples, seed 0). Pooled over trials: ours 26.7% (45), public 23.7% (80).
- The 5 tasks the public run never passed were never passed by us either. Every difference on the
  other 10 tasks is within one trial of three.
- Reading: our setup (Harbor 0.25.0, Fireworks serverless, Modal, temperature 0.7, 200-step cap)
  reproduces the public gpt-oss-120b pass rate within noise. Mixing public TB2 results with our runs
  on the synthetic sets is supported for this model. The one-line prompt difference of the 2025-11-01
  template did not show up as a measurable effect at this sample size.
- Limits: 15 tasks and 3 trials cannot detect a difference smaller than about 10 points. A second
  model from the Feb 2026 public runs (identical prompt template) is still wanted; none is serverless.

## Results, second model: gpt-oss-20b (run 2026-11-17)

Same 15 tasks × 3 trials, same settings (temperature 0.7, `max_turns: 200`, Modal), model served with vLLM
0.33.0 on one Babel L40S at 131,072 context (`configs/jobs/tb2__gpt-oss-20b__e2.yaml`). Public run:
`openai/gpt-oss-20b@together_ai`, Terminus-2, 2025-11-01, 80 trials on these tasks.

- 45 of 45 trials finished, 0 exceptions, 0 passed. Public: 1 of 80 passed (prove-plus-comm, 1 of 5).
- Per-task mean pass rate: ours 0.0%, public 1.3%, difference -1.3 points, bootstrap 95% CI over tasks
  [-4.0, 0.0] (5,000 resamples, seed 0).
- Trial length agrees: median wall time 1.8 min (public 1.7 min), median output tokens 4,534 (public 3,673).
- Reading: consistent with the public run, but weak evidence. The 15 tasks were picked for gpt-oss-120b,
  and gpt-oss-20b is at the floor on them, so this check could only catch a setup that makes the model
  much better, not one that makes it worse. The matching trial lengths are the stronger sign that the
  agent loop behaves the same.
