# Report draft: Method and Ethical Considerations

Draft written 2026-11-19 from `docs/e1-settings.md`, `docs/e2-calibration.md`, `docs/babel.md`,
`docs/e7-sanity.md`, the results files in `results/`, and teammate docs on branch `p2` read at commit
`19e6803` (`docs/data.md`, `docs/e5-e6-runs.md`, `docs/p2-handover.md`). The Data section (task sets,
sampling, the exclusion list, the E7 sanity results) is drafted in `docs/data.md` on branch `p2`; this
file only points to it. Items marked **[open]** are listed under "Still open" at the end.

## Method

### Agent and harness

Every trial runs the Terminus-2 agent inside Harbor 0.25.0 (`uv.lock`), used as an unmodified
dependency. We use Terminus-2 for all three task sets because the public Terminal-Bench 2.0 (TB2)
trajectories we reuse (`yoonholee/terminalbench-trajectories`) were produced with it, and the
comparison is only meaningful if the agent is held fixed.

Settings were chosen to match the public TB2 runs (E1, `docs/e1-settings.md`):

| Setting | Value | Why |
| --- | --- | --- |
| Sampling temperature | 0.7 | Terminus-2 default up to at least Harbor 0.1.44, the latest version the public runs could have used; Harbor 0.25.0 leaves it unset, so we set it explicitly |
| Prompt template | as shipped in Harbor 0.25.0 | byte-identical to Harbor 0.1.42-0.1.44 (public DeepSeek-V3.2 run); one line differs from the template of the 2025-11-01 public runs (gpt-oss models) |
| Turn limit | none | the public glm-5 run (Feb 2026) has trials over 300 agent steps, so it was not capped; the public DeepSeek-V3.2 run's step maximum was not checked |
| Time limit | each task's own `agent.timeout_sec` | as in the public runs |
| Context summarization, parser, reasoning effort | Terminus-2 defaults (summarization on, JSON parser, reasoning effort unset) | unchanged from the public runs |
| TB2 task version | registry commit `69671fba` | the version every public run used |

**Turn-limit difference for the gpt-oss models.** The 2025-11-01 public runs of gpt-oss-20b and
gpt-oss-120b were capped at 200 agent steps; our synthetic-set runs have no cap. We counted agent
steps in the 957 gpt-oss trajectories on Nemotron and TerminalWorld (of 1,047 trial directories; the
other 90 have none: 47 are the superseded DNS-error trials, the rest image build and runtime errors). Three exceed 200 steps (317, 370 and 638), and
all three ended with reward 0. No gpt-oss trial passed after step 200, so a cap would not have turned
any recorded pass into a fail. The E2 calibration runs used the cap to match the public data.

### Models and serving

| Model | Total parameters | Served by | Terminus-2 context setting (in / out) | TB2 results | Synthetic-set sandboxes |
| --- | --- | --- | --- | --- | --- |
| DeepSeek-V3.2 | 685B, mixture of experts | Fireworks on-demand deployment, 8x H200, FP8 | 163,840 / 163,840 | public (DeepSeek API, 2026-02-07) | Modal |
| gpt-oss-120b | 117B, mixture of experts | Fireworks serverless | 131,072 / 32,768 | public (Together AI, 2025-11-01) | Modal |
| gpt-oss-20b | 21B, mixture of experts | vLLM 0.33.0, 1x L40S (Babel cluster), served at 131,072 | 131,072 / 131,072 | public (Together AI, 2025-11-01) | Modal |
| Qwen3.5-9B | 9.7B | vLLM 0.33.0, 1x L40S (Babel), served at 131,072 | 131,072 / 32,768 | ours (E5) | **Sail** |
| Qwen3-8B | 8.2B | vLLM 0.33.0, 1x L40S (Babel), served at 40,960 | 40,960 / 32,768 | ours (E5) | Modal |
| Nemotron-Terminal-8B | 8.2B | vLLM 0.33.0, 1x L40S (Babel), served at 40,960 | 40,960 / 32,768 | ours (E5) | Modal |

- Parameter counts are `safetensors.total` from the Hugging Face model API; the mixture-of-experts
  label comes from each model's `config.json` (256, 128 and 32 routed experts). DeepSeek-V3.2's 685B
  includes all released weights.
- The context column is the `model_info` Harbor passes to Terminus-2 (`configs/models.yaml`; for
  Qwen3-8B and Nemotron-Terminal-8B, the copy on branch `p2`). For the
  provider models it is LiteLLM's table entry for the slug; for DeepSeek-V3.2 it is the entry for the
  public run's slug and was not checked against the Fireworks deployment. For the vLLM models the
  served limit is vLLM's `--max-model-len`, given in the "Served by" column (from the Babel job logs
  of our runs and `scripts/babel/submit_p2.sh` on branch `p2`).
- No job overrides a model's chat template, so each model runs with its default thinking behavior.
  For DeepSeek-V3.2 that is thinking on, the Fireworks default; the public DeepSeek-API run almost
  certainly also had it on (about 545 hidden output tokens per agent step in the public data,
  inferred from token counts because the public data stores no reasoning text). vLLM separates
  reasoning from the answer with `--reasoning-parser openai_gptoss` (gpt-oss-20b) and `qwen3` (the Qwen
  and Nemotron-Terminal models); for our gpt-oss-20b and Qwen3.5-9B jobs this is in the vLLM server
  logs, for the matched pair in `scripts/babel/submit_p2.sh` (branch `p2`).
- Qwen3-8B and Nemotron-Terminal-8B share every setting, so they form a matched pair (base model and
  its terminal fine-tune). Their 40,960-token window is Qwen3-8B's native context and, per
  `docs/e5-e6-runs.md`, the setting the Nemotron-Terminal paper evaluated with.
- Open models run on the Babel cluster inside one Slurm job that starts vLLM, points Harbor at it on
  the same node, and resumes the Harbor job after preemption (`scripts/babel/run_with_vllm.sbatch`,
  branch `p2`). Trials killed by a lost server are deleted and rerun; they are not counted as failures.
- Long runs against provider models moved to Babel CPU nodes after a laptop went to sleep during two
  runs. The 47 gpt-oss-120b trials that ended in DNS errors were rerun with identical settings.

### Trials and scoring

- Trials per task: TB2 3 (where we run it; the public data has about 5), TerminalWorld 2, Nemotron 1.
- Concurrency: the full E4, E5 and E6 runs ran 16 trials at a time by default (`configs/run.yaml`,
  `docs/e5-e6-runs.md` on branch `p2`), except DeepSeek-V3.2, which ran 32 at a time on its dedicated
  deployment (`scripts/run_fireworks_deployment.py`, branch `p2`); the E2 calibration jobs ran 8.
  Concurrency does not change what a trial does, only how many run at once. Harbor's `max_retries` is 2.
- A trial's outcome is the task verifier's binary reward. A trial that hits the task's time limit and
  is then verified counts as a pass or a fail like any other.
- A trial with no reward at all (image build failure, verifier crash, no reward file) counts as
  **missing, not failed** (`analysis/load_results.py`, branch `p2`). Scores are per-task mean pass rates
  over the trials that have a reward.
- Every analysis drops the tasks in the exclusion list described in the Data section. Where our results
  are compared with the public runs, TB2 uses the 78 tasks whose environment still works
  (`tasks/tb2_unstable.txt` on branch `p2` lists the other 11).

### Calibration of our setup against the public runs (E2)

We reran 15 TB2 tasks (3 trials each) for two models present in the public data, with the same
settings including the 200-step cap:

| Model | Ours | Public | Difference, 95% CI over tasks |
| --- | --- | --- | --- |
| gpt-oss-120b (Fireworks serverless) | 26.7% (45 trials) | 24.2% (80 trials) | +2.4 points, [-6.0, +11.1] |
| gpt-oss-20b (vLLM on Babel) | 0.0% (45 trials) | 1.3% (80 trials) | -1.3 points, [-4.0, 0.0] |

Per-task mean pass rates; bootstrap over tasks, 5,000 resamples. For gpt-oss-120b our setup reproduces
the public pass rate within noise, and the 5 tasks the public run never solved were never solved by us
either. gpt-oss-20b is at the floor on these tasks, so its check can only catch a setup that makes the
model much better; its matching trial length (median 1.8 vs 1.7 minutes) is the stronger sign that the
agent loop behaves the same. With 15 tasks and 3 trials the check cannot detect differences below
about 10 points. Neither Fireworks nor Sail serves a model from the 2026 public runs serverless, so the
calibration covers only the 2025-11-01 runs.

### Sanity baselines (E7)

`nop` (does nothing) runs on every task, and `oracle` (runs the reference solution) on TB2 and
TerminalWorld; Nemotron tasks ship no reference solutions. See the Data section and `docs/e7-sanity.md`.

### Sandboxes

Each trial runs in its own remote container. Every run whose results we use ran on Modal, except the
Qwen3.5-9B runs on Nemotron and TerminalWorld, which used Sail (all but 10 TerminalWorld trials,
see below). A Sail round that filled E5/E6 gaps
(`rerun1`, `docs/p2-handover.md` on branch `p2`) was discarded because Sail could not build some images. The two providers are not interchangeable:

- The 34 Nemotron `dependency_management` tasks verify only if the agent leaves a system-wide `pip`
  installed (`docs/e7-sanity.md`, section 1). On Sail, Qwen3.5-9B has a reward on all 34 (7 passed);
  on Modal most trials of these tasks end without a reward (DeepSeek-V3.2 has 12 scored trials,
  gpt-oss-120b 9, gpt-oss-20b 3). These tasks are excluded from every analysis, so the difference does
  not reach the results.
- 5 TerminalWorld tasks that ran on Modal for every other model produced no reward for Qwen3.5-9B on
  Sail: four failed to build (`tw_100459`, `tw_177860`, `tw_20074`, `tw_99185`, `ImageBuildError`) and
  one failed during execution (`tw_488034`, `SailboxExecutionError`). Their 10 trials were rerun on
  Modal with otherwise identical settings (job `terminalworld__qwen3.5-9b__full-rerun-modal`, 10 of 10
  scored, 7 passed) and replace the Sail errors in `results/e4_qwen3.5-9b.csv`. After exclusions every
  E4 model now has 154 scored TerminalWorld trials over the same 77 tasks.
- The rerun mattered for the ranking. On the 72 tasks all four models shared before it, Qwen3.5-9B
  scored 27.1% against gpt-oss-120b's 28.5%; on all 77 tasks it scores 29.9% (46 of 154 trials)
  against 27.9% (43 of 154), so the two models swap places on TerminalWorld. Missing trials can bias a
  ranking when the missing tasks are not a random subset; DeepSeek-V3.2 passed each of these 5 at least once.

### Compute and cost

Babel GPUs are free to the course (`docs/p2-handover.md`, branch `p2`). Paid resources were provider inference (Fireworks) and sandboxes
(Modal, Sail).

| Item | Cost | Source |
| --- | --- | --- |
| gpt-oss-120b, Fireworks serverless, E4 (Nemotron + TerminalWorld) | $3.03 | sum of Harbor's `cost_usd` (the `cost` column of `results/e4_gpt-oss-120b.csv`) |
| gpt-oss-120b, Fireworks serverless, E2 | $0.92 | same field, `docs/e2-calibration.md` |
| DeepSeek-V3.2, Fireworks deployment, Nemotron 224 tasks | about $93 (87 min at about $64/h) | `docs/p2-handover.md` (branch `p2`) |
| DeepSeek-V3.2, Fireworks deployment, other runs and tests | **[open]** | Fireworks dashboards |
| Modal sandboxes, E7 sanity runs | $3.54 | `docs/e7-sanity.md` |
| Modal sandboxes, "every run, including E4" on one member's workspace | $289 | `docs/p2-handover.md` (branch `p2`); whether it includes the `rerun2` round, billed to another workspace, is **[open]** |
| Modal sandboxes, E2 and the other E4 runs | **[open]** | Modal dashboards |
| Sail sandboxes, Qwen3.5-9B E4 | **[open]** | Sail dashboard |

- Harbor's `cost_usd` prices cached input tokens at a lower cached-token rate (LiteLLM's price table).
  Most gpt-oss-120b input tokens were cache hits, so multiplying all tokens by the uncached list price
  ($0.15 in, $0.60 out per million) gives $10.90 instead of $3.03 for E4. For the E2 run and the two
  pilot jobs, `cost_usd` sums to $1.02 against $0.98 on a Fireworks bill read the same day, possibly
  before the last pilot was billed; the uncached list price would give $3.18. `cost_usd` is therefore
  the better estimate, but the final bill has not been read.
- DeepSeek-V3.2 is billed by deployment hour, so the `cost` column in its results file does not reflect
  what it cost and must not be summed.
- Trial wall time (start to finish, including environment setup and verification) in the E4 results files sums to 208 trial-hours over the four
  models. It covers only the 1,836 trials with a reward; the 164 trials in the matching `.errors.csv`
  files are not included, so total sandbox time was higher.

### Statistical analysis (planned; code not written yet)

- RQ1: for each pair of task sets, rank the models by mean per-task pass rate and compute Kendall's tau
  and Spearman's rho, with 95% bootstrap confidence intervals from resampling tasks.
- RQ2: flag broken synthetic tasks as too easy (every model passes), unsolvable (no model passes, then
  an LLM check and a hand check), loose tests (`nop` passes), or wrong tests (an LLM judge finds a
  mismatch between instruction and tests, then a hand check). Two people hand-label about 100 tasks; we
  report Cohen's kappa and the filters' precision and recall against those labels.
- RQ3: remove flagged tasks and recompute RQ1. A task that every model passes, or every model fails,
  adds the same score to every model and cannot change a ranking, so removing it is reported as a cost
  saving, separately from the effect on agreement. Any filter that uses cross-model solve rates
  computes them from models held out of the RQ1 comparison.

## Ethical Considerations

- **Licenses and redistribution.** Nemotron-Terminal-Synthetic-Tasks and TerminalWorld are released
  under CC BY 4.0, and the public TB2 trajectories under Apache 2.0 (Hugging Face dataset API, `tags`
  field). The TB2 tasks and Harbor are Apache 2.0 (GitHub repository API, `license.spdx_id`). Our
  repository stores only task IDs and per-trial summary rows (pass, tokens, time, cost); it never
  stores tasks, model outputs or trajectories.
- **Data from real people.** TerminalWorld tasks are built from real terminal recordings. We use only
  the released Verified split, as published, and do not try to trace tasks back to the people who
  recorded them. Trajectories, which can echo task content, stay outside the repository.
- **Executing model-written commands.** The agents run arbitrary shell commands, each trial in its own
  isolated remote sandbox. Terminus-2 runs in the Harbor process outside the sandbox and sends shell
  commands into it. Harbor forwards host environment variables into a sandbox only when a task's
  `task.toml` or the job config asks for them. Our job configs set none, and none of the 400 Nemotron
  and TerminalWorld tasks asks for any; for TB2, only the 25 task files cached locally were checked
  (none asks). vLLM serves without authentication. The vLLM servers behind our E2 and E4 runs were
  bound to `127.0.0.1` on the compute node (vLLM server logs) and stopped with the job
  (`run_with_vllm.sbatch`, branch `p2`), and the E5/E6 runs use the same script (`docs/e5-e6-runs.md`). The Week 1
  connectivity tests (`serve_model.sbatch`, `docs/babel.md`) exposed servers on the cluster network
  while they ran; they produced no reported results.
- **Cost and energy.** Agent benchmarks are expensive: over 208 trial-hours of sandbox time for the four
  E4 models alone, plus GPU time for the open models and an 8-GPU deployment for DeepSeek-V3.2.
  Preempted jobs left sandboxes running after their trials ended (8 and 64 on Modal, 15 on Sail); they
  were terminated, and every job is now followed by a check for such sandboxes. One goal of RQ3 is to
  show how much of this cost a smaller, filtered task set can save.
- **Conflicts that affect fairness between models.** DeepSeek-V3.2 generated the Nemotron tasks and is
  also one of the evaluated models, and Nemotron-Terminal-8B was fine-tuned on trajectories from the
  same task generator. Both can favor these models on Nemotron tasks. The analysis plans to measure
  both effects and report them rather than treat them as noise.
- **Limits of the claims.** Rankings rest on six models, a few trials per task and binary rewards. A
  high rank agreement would not show that synthetic tasks can replace human-written ones in general,
  and a low one would not show they are useless. We report confidence intervals and avoid claims beyond
  the models and task sets measured.

## Still open

1. **Qwen3.5-9B on Sail.** The 5-task gap is closed, but 144 of its 154 TerminalWorld trials and all
   its Nemotron trials still ran on Sail, against the P2 handover rule "use only Modal results". The
   team decides whether to report this as a limitation (no rerun) or rerun the model on Modal.
2. **Cost cells marked [open].** Each member reads their Fireworks, Modal and Sail dashboards for
   November and fills the table.
3. **GPU hours on Babel** for the open models (`sacct` per member), if the report gives compute in
   GPU-hours.
4. **Disclosure of AI assistance** in the research process, if the course requires it.
