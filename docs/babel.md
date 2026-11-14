# Serving open models on Babel (2026-11-05)

Terminus-2 runs in the Harbor process on the laptop, so each model server on Babel is reached through an SSH tunnel. All GPU work goes through `sbatch`; the login node only submits and monitors.

## Setup facts

- **Storage:** Babel home directories are small NFS quotas, so nothing large lives there. Weights, venv, uv cache and the vLLM compile cache go to `/data/user_data/$USER/str/` (`HF_HOME=.../str/hf`). `/data` is visible on compute nodes only, not on the login node. Slurm logs are in `~/synthetic-task-reliability/logs/` (small).
- **Partition:** the `general` partition admits only QoS `normal`, which the account used for testing did not have (`Invalid qos specification`). The script therefore uses `--partition=preempt --qos=preempt_qos`, and each person passes their own `--account`. Preempt jobs can be killed by higher-priority jobs: the Nemotron job was preempted once (about 4 minutes in) and requeued automatically. If your account has QoS `normal`, you can override with `--partition=general --qos=normal` on the command line.
- **Script:** `scripts/babel/serve_model.sbatch <hf-id> <port>`, with `--gres=gpu:L40S:<n>` (tensor parallel size is taken from the GPU count). vLLM `0.33.0` in a `uv` venv, Python 3.12, plus `ninja` (vLLM's torch.compile needs it on PATH; the first run failed without it). Optional env `REASONING_PARSER`. Compute nodes are shared, so the script moves to the next free port if the requested one is taken (it happened once); it prints `SERVING_PORT=`.
- **Tunnel:** use a dedicated connection, `ssh -f -N -o ControlPath=none -o ControlMaster=no -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -L <port>:<node>:<port> babel`. A tunnel through the shared ControlMaster connection died when the master timed out (`ControlPersist 10m`), which broke the first Harbor run with a connection error.
- Hugging Face check: all four IDs return 200 and none is gated, except that `Qwen/Qwen3-Coder-30B` returns 401 (no such repo). The correct ID is `Qwen/Qwen3-Coder-30B-A3B-Instruct`.

## Start a server

The repo is not cloned on Babel, so the script lives in `~/synthetic-task-reliability/` there. To refresh it after a change in the repo, run from the repo root: `scp scripts/babel/serve_model.sbatch babel:synthetic-task-reliability/`. Create the log directory once: `ssh babel 'mkdir -p ~/synthetic-task-reliability/logs'`. Submit one job at a time from that directory (the script writes `logs/<job-name>-<jobid>.out` relative to it). The job name sets the log file name.

```bash
ssh babel 'cd ~/synthetic-task-reliability && sbatch --account=<account> --job-name=serve-qwen3-8b --gres=gpu:L40S:1 --export=ALL,REASONING_PARSER=qwen3 serve_model.sbatch Qwen/Qwen3-8B 8001'
ssh babel 'cd ~/synthetic-task-reliability && sbatch --account=<account> --job-name=serve-nemotron-terminal-8b --gres=gpu:L40S:1 --export=ALL,REASONING_PARSER=qwen3 serve_model.sbatch nvidia/Nemotron-Terminal-8B 8002'
ssh babel 'cd ~/synthetic-task-reliability && sbatch --account=<account> --job-name=serve-gpt-oss-20b --gres=gpu:L40S:1 --export=ALL,REASONING_PARSER=openai_gptoss,MAX_MODEL_LEN=131072 serve_model.sbatch openai/gpt-oss-20b 8003'
ssh babel 'cd ~/synthetic-task-reliability && sbatch --account=<account> --job-name=serve-qwen3-coder-30b --gres=gpu:L40S:2 serve_model.sbatch Qwen/Qwen3-Coder-30B-A3B-Instruct 8004'
```

Cancel a server with `ssh babel 'scancel <jobid>'` for your own job ID only (never `scancel --me` if you have other jobs). If `--gres` is missing, the script exits with an error.

Account and exposure notes:
- Replace `<account>` with your own Slurm account: `ssh babel 'sacctmgr show assoc user=$USER format=account,qos'`.
- The server binds `0.0.0.0` and has no API key, so anyone on the Babel cluster network can reach it while it runs. Do not leave servers running idle.

## Open the tunnel

1. Find the node: `ssh babel 'squeue --me -o "%i %j %T %N"'` (state must be `RUNNING`).
2. Wait for readiness and read the real port: `ssh babel 'grep -E "SERVING_PORT|startup complete" ~/synthetic-task-reliability/logs/<job-name>-<jobid>.out'`. `SERVING_PORT=` can be higher than the requested port if that port was taken on the node.
3. Open the tunnel, using the local port from `configs/models.yaml` (8001 to 8004) and the node and `SERVING_PORT` from steps 1 and 2:
   `ssh -o ControlPath=none -o ExitOnForwardFailure=yes -N -L <models.yaml port>:<node>:<SERVING_PORT> babel`
   Add `-f` to run it in the background. The local port stays as `models.yaml` has it even if the remote port shifted.
4. Check it: `curl localhost:<models.yaml port>/v1/models` should list the model ID.

Preemption: the job runs on the preempt partition with `--requeue`. If it is preempted, it restarts on a different node and possibly a different port, so the tunnel must be closed and reopened with the new node and `SERVING_PORT`. Harbor trials running during the outage fail with connection errors and must be rerun.

## Per-model outcome

| Alias | HF ID | GPUs | Port | Reasoning parser | Queue time | Loaded GPU memory | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3-8b` | `Qwen/Qwen3-8B` | 1 L40S | 8001 | `qwen3` | about 30 s | 41.9 GB of 46 GB (weights 15.3 GiB) | usable, Terminus-2 trial ran |
| `nemotron-terminal-8b` | `nvidia/Nemotron-Terminal-8B` | 1 L40S | 8002 | `qwen3` | about 1.5 min, then preempted and requeued (about 3 min more) | 42.0 GB (weights 15.3 GiB) | usable |
| `gpt-oss-20b` | `openai/gpt-oss-20b` | 1 L40S | 8003 | `openai_gptoss` | about 10 s | 41.5 GB (weights 13.8 GiB; first-time weight download took 125 s) | usable |
| `qwen3-coder-30b` | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | 2 L40S | 8004 | none | about 14 min including the first-time weight download (loading took 480 s) | 42.3 GB on each of 2 GPUs (weights 28.5 GiB per GPU) | usable |

Memory is near 42 GB because vLLM reserves 90% of the GPU for KV cache by default; the weights alone are the "weights" figure. Every model answered one chat completion. The 8B models need 1 GPU, so one 8-GPU node can host several at once.

## Findings

- **api_base reaches the server.** The vLLM log for the Qwen3-8B job shows `POST /v1/chat/completions` entries from the Harbor run (and a failed first run reached the server once before the tunnel died).
- **Terminus-2 parses the replies.** In `agent/trajectory.json` for `tw_39289`, the Qwen3-8B steps are parsed into analysis/plan fields and commands. The `qwen3` reasoning parser moves the thinking into a separate `reasoning` field, so `content` holds only the answer. Caveat: if a reply is cut off during thinking, `content` is `null`. Nemotron-Terminal-8B thinks long (292 tokens, 284 of them reasoning, for "say hi in 3 words"), so `max_output_tokens: 4096` may truncate some replies. Terminus-2 parsing was only checked on Qwen3-8B; Nemotron, gpt-oss and Qwen3-Coder were only checked with a plain chat completion.
- **Tokens are collected.** `collect_results.py` gave `tokens_in=2184`, `tokens_out=2128`, `wall_time=76.1`, `pass=0` for `tw_39289`. `cost` is blank (prices are 0).
- Pilot task: `tw_39289` instead of the first line of `tasks/pilot_terminalworld.txt`, which does not build on an arm64 laptop.
- No model needed a license or gate.
- **gpt-oss-20b at 131K (2026-11-14):** served with `MAX_MODEL_LEN=131072` on 1 L40S, it started and answered a chat completion. vLLM reported a KV cache of 1,059,456 tokens, so about 8 requests at the full 131,072 tokens fit at once. The other models still use 32768.
- Not tested: Terminus-2 with the other three models, long prompts near the limit, concurrent requests.
- **Open item:** `max_output_tokens: 4096` may truncate Nemotron-Terminal-8B (long thinking). It must be tested through Terminus-2 before the Week 2 runs, along with gpt-oss-20b and Qwen3-Coder-30B, which have only had a plain chat completion.
