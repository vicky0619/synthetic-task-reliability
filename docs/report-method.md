# Report draft: Method and Ethical Considerations

Draft written 2026-11-19 from `docs/e1-settings.md`, `docs/e2-calibration.md`, `docs/babel.md`,
`docs/e7-sanity.md`, the results files in `results/`, and teammate docs on branch `p2` read at commit
`19e6803` (`docs/data.md`, `docs/e5-e6-runs.md`, `docs/p2-handover.md`). The Data section (task sets,
sampling, the exclusion list, the E7 sanity results) is drafted in `docs/data.md` on branch `p2`; this
file only points to it. Unresolved items are listed under "Still open" at the end.
Updated 2026-11-24 for the Qwen3.5-9B rerun on Modal (`results/e4_qwen3.5-9b.csv` at `6c0c591`) and
2026-11-28 for the statistics of `analysis/a1_rank_agreement.py` (branch `p4-a1`) and the cost totals.

**Frozen 2026-11-28.** The report text is maintained in the team Overleaf (`method.tex`, `ethics.tex`,
and the Limitations section of the main file). This file is no longer updated; it is kept as the record
of where each number in those sections comes from.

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
| Qwen3.5-9B | 9.7B | vLLM 0.33.0, 1x L40S (Babel), served at 131,072 | 131,072 / 32,768 | ours (E5) | Modal |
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
- Every analysis drops the tasks in the exclusion list described in the Data section. The team uses
  the 44-task list `tasks/exclude_analysis.txt` on `p3/analysis` (TerminalWorld 91 tasks left; `p2`
  has used the same list since `3808e0e`). The earlier 56-task list (`p2` at `7226851`, TerminalWorld
  77 scored) appears below only where the two differ. Where our
  results are compared with the public runs, TB2 uses the 78 tasks whose environment still works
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

Each trial runs in its own remote container on Modal, and every result we report comes from Modal.
Qwen3.5-9B first ran Nemotron and TerminalWorld on a second provider, Sail. We reran both sets on Modal
with otherwise identical settings (jobs `nemotron__qwen3.5-9b__full-modal`,
`terminalworld__qwen3.5-9b__full-modal` and `terminalworld__qwen3.5-9b__full-rerun-modal`); the Modal
results are `results/e4_qwen3.5-9b.csv`, and the Sail results are kept in
`results/e4_qwen3.5-9b.sail.csv` only for the comparison below. A Sail round that filled E5/E6 gaps
(`rerun1`, `docs/p2-handover.md` on branch `p2`) was discarded because Sail could not build some
images. The two providers are not interchangeable:

- **Pass rates differ.** On the 264 Nemotron tasks both Qwen3.5-9B runs scored after exclusions, Modal
  gives 38.6% against Sail's 35.6% (+3.0 points, bootstrap 95% CI over tasks [-1.1, +7.2]; 21 tasks
  better on Modal, 13 on Sail). On TB2, the paired check on branch `p2` (`results/sandbox_check/`, 87
  shared tasks) gives Modal 22.2% against Sail 17.8% (+4.4 points, CI about [-1.9, +11]). On
  TerminalWorld the two agree within one point (30.5% against 29.9% on the 77 tasks left by the
  56-task list; 31.1% against 31.7% on the 90 of the 91 tasks left by the 44-task list that both runs
  scored). The Sail file used here already contains the 5 TerminalWorld tasks rerun on Modal (below).
- **The difference is large enough to change a ranking.** On Nemotron, Qwen3.5-9B (38.6%, 264 tasks)
  and gpt-oss-120b (38.5%, 260 tasks) are 0.1 points apart, and 39.0% against 38.2% on the 259 tasks
  all four E4 models share. With the Sail results gpt-oss-120b ranked above Qwen3.5-9B; with the Modal
  results the order reverses, so the two are effectively tied.
- **Missing tasks differ.** 5 TerminalWorld tasks that ran on Modal for every other model produced no
  reward for Qwen3.5-9B on Sail: four failed to build (`tw_100459`, `tw_177860`, `tw_20074`,
  `tw_99185`, `ImageBuildError`) and one failed during execution (`tw_488034`,
  `SailboxExecutionError`). Rerunning only these 5 on Modal (10 of 10 trials scored, 7 passed) already
  swapped Qwen3.5-9B and gpt-oss-120b on TerminalWorld: 27.1% against 28.5% on the 72 tasks shared
  before, 29.9% against 27.9% on all 77. Missing trials bias a ranking when the missing tasks are not a
  random subset; DeepSeek-V3.2 passed each of these 5 at least once.
- **Some verifiers depend on the provider.** The 34 Nemotron `dependency_management` tasks verify only
  if the agent leaves a system-wide `pip` installed (`docs/e7-sanity.md`, section 1). On Sail,
  Qwen3.5-9B had a reward on all 34 (7 passed); on Modal most trials of these tasks end without a
  reward. These tasks are excluded from every analysis, so the difference does not reach the results.

After the rerun, every E4 model is scored on the same TerminalWorld tasks (91 under the 44-task list, 77
under the earlier 56-task list, 2 trials each). On Nemotron the four models are scored on 260 to 265 of
the 265 tasks left after exclusions (259 shared); the gaps are trials that ended without a reward.

### Compute and cost

Babel GPUs are free to the course (`docs/p2-handover.md`, branch `p2`). Paid resources were provider inference (Fireworks) and sandboxes
(Modal, Sail).

| Provider | Cost | Source |
| --- | --- | --- |
| Fireworks (inference), three accounts | $490.01 (158.95 + 165.53 + 165.53) | each account's dashboard, reported 2026-11-28 |
| Modal (sandboxes), three workspaces | $609.25 (67.39 + 287.82 + 254.04) | dashboards; one of them `modal billing report --start 2026-11-01 --end 2026-11-29` |
| Sail (sandboxes, discarded runs), two accounts | $68.81 (6.23 + 62.58) | $500 starting credit minus the balance on 2026-11-28 |
| **Total** | **$1,168.07** (sandboxes 58%) | |

These are account totals, so they include pilots, calibration, sanity checks and discarded runs. One
Sail account was still being charged on 2026-11-28 (a sandbox left running), so its figure is a lower
bound. Items that can be separated within these totals:

| Item | Cost | Source |
| --- | --- | --- |
| gpt-oss-120b, Fireworks serverless, E4 (Nemotron + TerminalWorld) | $3.03 | sum of Harbor's `cost_usd` (the `cost` column of `results/e4_gpt-oss-120b.csv`) |
| gpt-oss-120b, Fireworks serverless, E2 | $0.92 | same field, `docs/e2-calibration.md` |
| DeepSeek-V3.2, Fireworks deployment, Nemotron 224 tasks | about $93 (87 min at about $64/h) | `docs/p2-handover.md` (branch `p2`) |
| Modal sandboxes, E7 sanity runs | $3.54 | `docs/e7-sanity.md` |
| Modal sandboxes, Qwen3.5-9B rerun on Modal (TerminalWorld and Nemotron) | $18.32 (10.43 + 7.89) | `modal billing report`, daily totals for 2026-11-21 and 11-22 |

- Harbor's `cost_usd` prices cached input tokens at a lower cached-token rate (LiteLLM's price table).
  Most gpt-oss-120b input tokens were cache hits, so multiplying all tokens by the uncached list price
  ($0.15 in, $0.60 out per million) gives $10.90 instead of $3.03 for E4. For the E2 run and the two
  pilot jobs, `cost_usd` sums to $1.02 against $0.98 on a Fireworks bill read the same day, possibly
  before the last pilot was billed; the uncached list price would give $3.18. `cost_usd` is therefore
  the better estimate, but the final bill has not been read.
- DeepSeek-V3.2 is billed by deployment hour, so the `cost` column in its results file does not reflect
  what it cost and must not be summed.
- Trial wall time (start to finish, including environment setup and verification) in the E4 results
  files sums to 204 trial-hours over the four models. It covers only the 1,829 trials with a reward;
  the 171 trials in the matching `.errors.csv` files and the discarded Sail run are not included, so
  total sandbox time was higher.

### Statistical analysis

- RQ1 (`analysis/a1_rank_agreement.py`, branch `p4-a1`): for each pair of task sets, rank the models
  by mean per-task pass rate and compute Kendall's tau-b and Spearman's rho. Each set uses only the
  tasks every compared model has a result for, and at most 3 trials per task (`--max-trials 3`,
  because the public TB2 data has about 5). 95% percentile confidence intervals from 10,000 bootstrap
  replicates (seed 13); each replicate resamples tasks within every set independently, with the same
  resampled tasks for all models of that set. With 6 models one swapped pair moves tau by 2/15.
- RQ2: flag broken synthetic tasks as too easy (every model passes), unsolvable (no model passes, then
  an LLM check and a hand check), loose tests (`nop` passes), or wrong tests (an LLM judge finds a
  mismatch between instruction and tests, then a hand check). Two people hand-label about 100 tasks; we
  report Cohen's kappa and the filters' precision and recall against those labels.
- RQ3: remove flagged tasks and recompute RQ1. A task that every model passes, or every model fails,
  adds the same score to every model and cannot change a ranking, so removing it is reported as a cost
  saving, separately from the effect on agreement. Whether the filters that use cross-model solve
  rates hold out the compared models was not found in the A7 code (branch `p4-a7`); see "Still open".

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
- **Cost and energy.** Agent benchmarks are expensive: over 204 trial-hours of sandbox time for the four
  E4 models alone, plus GPU time for the open models and an 8-GPU deployment for DeepSeek-V3.2.
  Preempted jobs left sandboxes running after their trials ended (8, 64 and 16 on Modal, 15 on Sail); they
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

1. **Held-out models in the filters.** The A7 owner states whether filters that use cross-model solve
   rates hold out the compared models (a TODO in the Overleaf Metric subsection).
2. **Which Fireworks account hosted the DeepSeek-V3.2 deployment.** Does not change the totals.
3. **GPU hours on Babel** for the open models (`sacct` per member), if the report gives compute in
   GPU-hours.
4. **Disclosure of AI assistance** in the research process, if the course requires it.
