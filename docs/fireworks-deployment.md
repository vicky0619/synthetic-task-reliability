# Running DeepSeek-V3.2 on a Fireworks deployment (E4)

DeepSeek-V3.2 is not served serverless on Fireworks or Sail, so it runs on a temporary dedicated
deployment: 8× H200, FP8 (shape `deepseek-v3p2-throughput`), about $64 per hour while the deployment
exists. `scripts/run_fireworks_deployment.py` creates the deployment, waits until it is ready, runs a
1-trial smoke, runs the job, and deletes the deployment on every exit path (finished, error, Ctrl-C,
time cap). Each teammate runs their slice on their own Fireworks and Modal accounts.

## Checked so far (2026-11-14 and 2026-11-15)

- The account allocated 8× H200. Ready time: over 15 minutes on the first try, under 5 minutes on
  the second.
- Harbor 1-trial smoke on the deployment: Nemotron `easy__data_querying_task_3238`, reward 1.0, 2 min.
- Thinking mode is on by default. The public TB2 DeepSeek run (DeepSeek API) also ran with thinking:
  about 545 output tokens per step that are not in the visible message, close to our ~561.
- The Fireworks bill showed $3.18 for both tests (about 22 minutes in total, about 2 minutes of it
  READY). The time before READY seems not to be billed; budget as if it were.
- Not yet measured: how many concurrent trials one deployment sustains. The first run measures it.

## One-time setup

1. Clone the repo, `git checkout week1-pilot`, install `uv`, then `uv sync`.
2. Copy `.env.example` to `.env` and fill in `FIREWORKS_AI_API_KEY` (note the `_AI_`),
   `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`. Never commit `.env`.
3. Prepare the task data: `uv run python scripts/prepare_tasks.py` (see `docs/runnability.md`).
4. Check: `set -a; . ./.env; set +a; uv run python scripts/run_fireworks_deployment.py --cleanup`
   should print nothing and exit 0.

## Run your slice

Run it on Babel, not on a laptop: a sleeping laptop froze one run for 85 minutes while the
deployment kept billing (about $90 lost). From the repo on Babel (`.env` with `chmod 600`):

```bash
sbatch --job-name=<name> scripts/babel/run_job.sbatch \
    uv run python scripts/run_fireworks_deployment.py --alias deepseek-v3.2 \
    --task-set <nemotron|terminalworld> [--tasks <your slice file>] \
    --max-minutes <cap> --concurrency 32 --smoke-task <a quick task id>
```

The deployment scales to zero after 5 idle minutes, and the script stops if the machine was
suspended or no trial finished for 30 minutes. Pick a quick `--smoke-task`; a smoke trial that hits
the task's own timeout still counts as OK but costs that whole timeout.

- `--max-minutes` is the cap from creation to deletion (it can run about 3 minutes over). At $64/h, 120 minutes is about $128.
  Leave room in your $200.
- Trials per task come from `configs/run.yaml` (Nemotron 1, TerminalWorld 2).
- Results go to `results/<task_set>__deepseek-v3.2__full-<run id>.csv`. Trials that were still running
  at the cap are recorded as unfinished. Send the CSV and the console log to the runs owner.
- Keep the laptop awake and online for the whole run (`caffeinate -i` on macOS).

## If something goes wrong

- Script killed hard (laptop closed, `kill -9`): run the `--cleanup` command above right away. It
  deletes every deployment this script created. Then check the Fireworks dashboard: Deployments
  should be empty.
- Check that no Modal sandboxes are left: Modal dashboard, app `__harbor__`, no running containers.
  The script terminates leftovers itself, but check after a crash.
