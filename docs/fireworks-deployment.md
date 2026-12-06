# How to run DeepSeek-V3.2 on your own Fireworks credit (E4)

Fireworks does not serve DeepSeek-V3.2 serverless. The script below rents a dedicated deployment
(8× H200, about $64 per hour), runs your tasks on it, and deletes it when done. You only run one
command; the rest is automatic. Total setup is about 15 minutes; the run takes 1–2 hours.

## Before you start: your laptop must stay awake

The job runs from your laptop. If the laptop sleeps or loses Wi-Fi, the run freezes while the
deployment keeps billing. One run already lost about $90 this way.

- Plug in the charger and **do not close the lid** until the run is finished.
- macOS: the command in step 5 starts with `caffeinate -dims`, which keeps the Mac awake.
- Windows: Settings → System → Power → set "Sleep" to **Never** (plugged in) for the duration.
- Stay on a stable network (no VPN switching, no moving between Wi-Fi networks).

Safety nets in the script, in case something still goes wrong: the deployment scales itself to zero
after 5 idle minutes, the script stops if no trial finishes for 30 minutes, and there is a hard time
cap (`--max-minutes`).

## Step 1: get the code

All commands are for a bash or zsh terminal (macOS Terminal, Linux; on Windows use WSL).


```bash
git clone https://github.com/vicky0619/synthetic-task-reliability.git
cd synthetic-task-reliability
git checkout week1-pilot
```

Install `uv` if you do not have it (`curl -LsSf https://astral.sh/uv/install.sh | sh`), then:

```bash
uv sync
```

## Step 2: add your keys

```bash
cp .env.example .env
```

Open `.env` and fill in your own values:

- `FIREWORKS_AI_API_KEY` (note the `_AI_` in the middle; Fireworks dashboard → API Keys)
- `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` (Modal dashboard → Settings → API Tokens)

Never commit `.env` or paste its contents anywhere.

## Step 3: download the tasks

```bash
uv run python scripts/prepare_tasks.py
```

## Step 4: check that the keys work

```bash
set -a; . ./.env; set +a
uv run python scripts/run_fireworks_deployment.py --cleanup
```

No output and no error means it works.

## Step 5: run your share

In the same terminal (the keys must be loaded, see step 4). Use the line for your share.

**Nemotron, remaining 224 tasks:**

```bash
caffeinate -dims uv run python scripts/run_fireworks_deployment.py --alias deepseek-v3.2 \
  --task-set nemotron --tasks tasks/e4_deepseek_nemotron_rest.txt \
  --max-minutes 90 --concurrency 32 --smoke-task easy__data_querying_task_3238
```

**TerminalWorld, 100 tasks × 2 trials:**

```bash
caffeinate -dims uv run python scripts/run_fireworks_deployment.py --alias deepseek-v3.2 \
  --task-set terminalworld \
  --max-minutes 120 --concurrency 32 --smoke-task tw_507605
```

On Windows (WSL), drop `caffeinate -dims` from the front.

What you will see, in order:

1. `[deploy] created ...` and then a status line every 30 s while it starts (5–15 minutes).
2. `[deploy] ... READY` and `warm-up call: HTTP 200`.
3. `[run] smoke ok, starting full job`, then Harbor's progress output.
4. At the end: `[deploy] delete ...: HTTP 200, now ... DELETING`, `deployment lived N min`, and a
   line with `rows, ... errors, ... unfinished`.

Cost cap: `--max-minutes` × $64/h, so at most about $96 (Nemotron) or $128 (TerminalWorld).
Startup time appears not to be billed, so the real cost should be lower.

## Step 6: after the run

1. Fireworks dashboard → Deployments must be **empty**. If not, run the `--cleanup` command from
   step 4 again.
2. Send the new files in `results/` (the `.csv` and `.errors.csv` with `deepseek-v3.2` in the
   name) to the runs owner, or commit them to `week1-pilot`. Do **not** send or commit `jobs/`.

## If something goes wrong

- **You pressed Ctrl-C or the run errored:** the script deletes the deployment by itself. Check the
  dashboard anyway (step 6.1).
- **The laptop slept or the terminal was closed:** run the `--cleanup` command from step 4
  right away, then check the dashboard. Tell the runs owner which tasks finished (the CSV, if any).
- **`smoke failed`:** nothing was run, and the deployment is already deleted. Send the last 30
  lines of the output to the runs owner.

## Running from Babel instead (optional)

If you have a Babel account, you can run the same command through
`sbatch --job-name=<name> scripts/babel/run_job.sbatch uv run python scripts/run_fireworks_deployment.py ...`
from the repo on Babel (with `.env` set to `chmod 600`). Then the laptop can sleep.
