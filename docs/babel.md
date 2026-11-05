# Serving open models on Babel (2026-11-05)

Terminus-2 runs in the Harbor process on the laptop, so each model server on Babel is reached through an SSH tunnel. All GPU work goes through `sbatch`; the login node only submits and monitors.

## Setup facts

- **Storage:** home (`/home/vickytsa`, NFS) is 100% full (about 240 MB free), so nothing large lives there. Weights, venv, uv cache and the vLLM compile cache go to `/data/user_data/vickytsa/str/` (`HF_HOME=.../str/hf`). `/data` is visible on compute nodes only, not on the login node. Slurm logs are in `~/synthetic-task-reliability/logs/` (small).
- **Partition:** the brief's `general` partition is not usable. It admits only QoS `normal`, and account `gneubig` does not have it (`Invalid qos specification`). The script uses `--account=gneubig --partition=preempt --qos=preempt_qos`. Preempt jobs can be killed by higher-priority jobs: the Nemotron job was preempted once (about 4 minutes in) and requeued automatically. Ask the team whether another account or QoS is available for the full runs.
- **Script:** `scripts/babel/serve_model.sbatch <hf-id> <port>`, with `--gres=gpu:L40S:<n>` (tensor parallel size is taken from the GPU count). vLLM `0.33.0` in a `uv` venv, Python 3.12, plus `ninja` (vLLM's torch.compile needs it on PATH; the first run failed without it). Optional env `REASONING_PARSER`. Compute nodes are shared, so the script moves to the next free port if the requested one is taken (it happened once); it prints `SERVING_PORT=`.
- **Copying:** the script was copied with `scp` to `~/synthetic-task-reliability/` (the repo is not cloned on Babel).
- **Tunnel:** use a dedicated connection, `ssh -f -N -o ControlPath=none -o ControlMaster=no -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -L <port>:<node>:<port> babel`. A tunnel through the shared ControlMaster connection died when the master timed out (`ControlPersist 10m`), which broke the first Harbor run with a connection error.
- Hugging Face check: all four IDs return 200 and none is gated, except that `Qwen/Qwen3-Coder-30B` returns 401 (no such repo). The correct ID is `Qwen/Qwen3-Coder-30B-A3B-Instruct`.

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
- Pilot task: `tw_39289` instead of the first line of `tasks/pilot_terminalworld.txt`, which does not build on this Mac.
- No model needed a license or gate.
- Not tested: Terminus-2 with the other three models, long contexts (32768 is the served limit), concurrent requests.
- All jobs were cancelled and tunnels closed at the end of the task.
