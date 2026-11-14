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

## Results

Pending.
