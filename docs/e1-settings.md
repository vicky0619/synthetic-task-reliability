# E1: Terminus-2 settings vs. the public TB2 runs

Checked 2026-11-10 against `yoonholee/terminalbench-trajectories` (Terminus-2 rows only)
and the Harbor wheels on PyPI. Our setup: Harbor 0.25.0, TB2 from the Harbor registry.

## Which Harbor version each public run used

The dataset stores no run config, so versions are inferred from run dates and PyPI release dates.

| Model in public data | Run date | Harbor at that date |
| --- | --- | --- |
| gpt-oss-20b, gpt-oss-120b, Qwen3-Coder-480B (Together AI) | 2025-11-01 | before 0.1.0 (released 2025-11-02) |
| kimi-k2.5 (Kimi API) | 2026-01-27 | 0.1.42 |
| deepseek-v3.2 (DeepSeek API) | 2026-02-07 | 0.1.43 |
| glm-5 (Z.ai API) | 2026-02-14 | 0.1.44 |

## Settings

| Setting | Public runs | Ours | Status |
| --- | --- | --- | --- |
| Temperature | 0.7 (Terminus-2 default up to at least 0.1.44) | Harbor 0.25.0 default is unset (backend default) | **Fixed:** `configs/run.yaml` now sets `temperature: 0.7` for every Terminus-2 job |
| Prompt template | 0.1.42–0.1.44 templates are byte-identical to 0.25.0. The 2025-11-01 runs used an older template that differs by one line ("Most bash commands should end with a newline" vs. "You must end every command with a newline") | 0.25.0 template | Matches for kimi-k2.5, deepseek-v3.2, glm-5. One-line difference for the 2025-11-01 models |
| Turn limit | Feb 2026 runs: no cap (glm-5 has trials over 300 agent steps). 2025-11-01 runs: **capped at 200 agent steps** (106 gpt-oss-20b trials stop at exactly 200, none exceed it, and they end at a median 0.57 of the task timeout, so the cap stopped them, not the timeout) | No cap (default 1,000,000) | Matches the 2026 runs. The 2025-11-01 runs differ; this only matters if gpt-oss-20b or Qwen3-Coder-480B hit 200 steps on synthetic tasks |
| Timeouts | Each task's own `agent.timeout_sec` (600–12,000 s). Trial durations cluster at 1x the task timeout; only 3 of the 4,108 rows checked (duplicates included) run past agent + verifier timeout + 20 min | Each task's own timeout | Matches |
| Other Terminus-2 defaults | `reasoning_effort` unset, summarization on (threshold 8,000), `max_thinking_tokens` unset, parser `json` | Same in 0.25.0 | Matches |
| TB2 task version | Registry commit `69671fba` (2025-10-31). The next task change in `laude-institute/terminal-bench-2` is 2026-02-27 ("TB2.1"), after every public run | Same commit | Matches |
| Inference provider | Kimi API, DeepSeek API, Z.ai API, Together AI (Qwen3-Coder-480B is FP8) | Fireworks / Sail for API models | Differs. E2 calibration should check that pass rates still match |

## Data issues for whoever cleans the public data

- **Duplicate rows:** for gpt-oss-20b, gpt-oss-120b and Qwen3-Coder-480B every trial appears twice, once with
  `trial_id` and `started_at` and once without (same `trial_name`, duration and tokens). Deduplicate on
  `trial_name`. After that, these models have about 5 trials per task, like the others.
- **No trajectories for kimi-k2.5:** all 435 rows have empty `steps`. Pass/fail, tokens and duration are present.
- **Missing first prompt:** for deepseek-v3.2 and glm-5 the first user message is stored as a placeholder
  (`$31`), so the prompt cannot be checked from the data itself; the template match above comes from the
  Harbor version.
- **No token counts for glm-5:** `input_tokens` is 0 in every row.

## Still open

- Whether the public submitters overrode any default (for example temperature). The data does not record
  agent kwargs; the 200-step cap on the 2025-11-01 runs shows that at least one submission did.
- E2 calibration: 15 TB2 tasks × 2 public models × 3 trials, to confirm our pass rates match within noise.
