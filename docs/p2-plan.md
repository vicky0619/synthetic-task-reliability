# P2 implementation plan: data and training effects

Owner: P2. Branch: `p2`, cut from `week1-pilot` (which already has P3's E7 work) with
`p4-clean-public-tb2` merged in for `results/tb2_public.csv`. Written 2026-11-16.

P2 scope (from the experiment plan): E3, E5, E6, the Data section write-up, A4 and A5.
Report sections: Data and Related Work. Poster: layout and printing.

Deadlines: E5 and E6 runs by **Nov 21**, A4 and A5 by **Nov 24**, poster draft by Nov 25.

---

## Status (2026-11-16)

Implemented on `p2`: model settings, pilot/smoke/full job configs, `scripts/babel/run_with_vllm.sbatch`
(vLLM + Harbor on one Babel GPU node, survives preemption), `scripts/set_api_base.py`, `scripts/missing_trials.py`,
`make_job.py --task-sets/--task-list/--suffix`, `analysis/{load_results,a4_inflation,a5_self_preference,data_stats}.py`
with tests, `docs/data.md`, `docs/data_tables.md`. Run commands: **`docs/e5-e6-runs.md`**.
Decision 1 is drafted as option (a) in `docs/data.md`, pending team OK. Teacher model confirmed: Pi et al.
name DeepSeek-V3.2 as the generator of the synthetic tasks and trajectories.
Next: smoke → pilot → full runs, then A4/A5 on real data. Figures still to do.

## 1. What already exists (reuse it, don't rebuild)

| Piece | Where | State |
| --- | --- | --- |
| Seeded task lists | `scripts/sample_tasks.py`, `tasks/nemotron.txt` (300), `tasks/terminalworld.txt` (100), `tasks/tb2.txt` (89), `tasks/nemotron_excluded.txt` (731) | Done. Nemotron is stratified over 18 strata (easy/medium × 9 categories, 16–17 each), seed 11768, pinned HF revisions |
| Turning tasks into Harbor tasks | `scripts/prepare_tasks.py` → `data/tasks/{nemotron,terminalworld}` | Done |
| Build and runnability check | `docs/runnability.md`, `docs/e7-sanity.md`, `results/e7_sanity_flags.csv` | Done (P3). TB2 78/89 ok; TW 71/100 ok (6 build_fail, 23 oracle_fail); Nemotron 265 unverified (no reference solutions), 34 verifier_broken (`dependency_management`, needs `pip`), 1 noop_pass |
| Job configs | `scripts/make_job.py` + `configs/models.yaml` + `configs/run.yaml` | Done. Trials: TB2 3, TW 2, Nemotron 1. Temperature 0.7 (E1) |
| Serving 8B models on Babel | `scripts/babel/serve_model.sbatch`, `docs/babel.md` | `qwen3-8b` tested through Terminus-2. `nemotron-terminal-8b` served, **only tested with plain chat completion** |
| Running the client on Babel | `scripts/babel/run_job.sbatch` | Done |
| Collecting results | `scripts/collect_results.py` → `model,task_set,task_id,trial,pass,tokens_in,tokens_out,wall_time,cost` | Done. **This is the shared format we use** (the plan's `source/reward/steps` wording maps onto it) |
| Budget estimate | `analysis/estimate_budget.py` | Done |
| Public TB2 (cleaned) | `scripts/clean_public_tb2.py`, `results/tb2_public.csv` (P4) | Done. gpt-oss-20b/120b, qwen3-coder-480b, kimi-k2.5, deepseek-v3.2, glm-5 |
| E4 results so far | `results/e4_gpt-oss-120b.csv`, `results/nemotron__deepseek-v3.2__*.csv` | gpt-oss-120b done; DeepSeek-V3.2 Nemotron partial (~70/300) |

Not there yet: `qwen3.5-9b` in `models.yaml`, E5 and E6 job configs, any A4 or A5 code, the Data-section doc.

---

## 2. Decisions to make first (bring to the next sync)

1. **Nemotron "skill-based vs adapted" can't be built as planned.** Only skill-based tasks are released as
   runnable tasks (`nvidia/Nemotron-Terminal-Synthetic-Tasks` has nothing but `skill_based/`). The adapted
   stream (`dataset_adapters/{code,math,swe}.parquet` in `Nemotron-Terminal-Corpus`) holds only trajectories
   (`conversations`, `task`, `source`), with no environment or tests.
   Options:
   - **(a, recommended)** Drop the adapted subset. A3 splits Nemotron by **difficulty (easy/medium) and
     category** instead; the current sample is already stratified for that. Say so in the Data and
     Limitations sections.
   - (b) Build about 50 adapted tasks ourselves from the code/math adapter sources (instruction + answer file +
     pytest checker on a shared image). Costs about 1.5 days, and they would be our own tasks rather than
     Nemotron's, which weakens the comparison. Only worth it if P4 says A3 needs the split.
2. **Output-token cap for the 8B pair.** `models.yaml` caps output at 4096 with 32K context, and Qwen3 thinking
   can blow past that. Check the eval settings in Pi et al. 2026 (arXiv 2602.21193) and use the same values
   for **both** models. The pair has to share identical settings, or A4 isn't a clean comparison.
3. **Who serves Qwen3.5-9B.** It's in E4 (P1, synthetic sets) and E5 (P2, TB2). Proposal: P2 adds it and
   serves it for both, and P1 runs the synthetic-set jobs. It is `Qwen3_5ForConditionalGeneration`
   (image-text-to-text), so check that vLLM 0.33 serves it text-only.
4. **Which tasks count in the analyses.** Agree with P3 (A8) on one exclusion list (E7 flags). A4 and A5 report
   results on all tasks as the main numbers and on clean tasks only as a sensitivity check.

---

## 3. Work plan

### Phase 0: setup (Nov 16–17)

- [x] Create the `p2` branch from `week1-pilot` and merge `p4-clean-public-tb2`. 85/85 tests pass.
- [x] Add `qwen3.5-9b` to `configs/models.yaml` (Babel, port 8005, `task_sets` per decision 3) and add a serve
      line to `docs/babel.md`.
- [x] Settle decision 2 (40,960 context for both, the paper's eval setting; see `configs/models.yaml`). Set the same `model_info` for `qwen3-8b` and `nemotron-terminal-8b`.
- [ ] (configs ready: `configs/jobs/*__pilot-smoke.yaml`) Smoke tests through Terminus-2 (1 task each on `tasks/pilot_*.txt`): `nemotron-terminal-8b` on all 3 sets,
      `qwen3.5-9b` on TB2. Watch for tool-call/JSON parse failures, truncated thinking and context overflow.
- [x] Generate configs with `make_job.py`:
      `{tb2,terminalworld,nemotron}__{qwen3-8b,nemotron-terminal-8b}__full.yaml` and `tb2__qwen3.5-9b__full.yaml`.
- [ ] Pilot on the 10-task pilot lists for the pair, then run `analysis/estimate_budget.py` for Modal hours and $.

### Phase 1: runs (Nov 17–21)

Trial counts (from `run.yaml`):

| Job | Exp | Tasks × trials | Trials |
| --- | --- | --- | --- |
| TB2 × {qwen3-8b, nemotron-terminal-8b, qwen3.5-9b} | E5 | 89 × 3 × 3 | 801 |
| Nemotron × {qwen3-8b, nemotron-terminal-8b} | E6 | 300 × 1 × 2 | 600 |
| TerminalWorld × {qwen3-8b, nemotron-terminal-8b} | E6 | 100 × 2 × 2 | 400 |
| **Total** | | | **1,801** |

Order (A4 needs the pair on all 3 sets, so the pair goes first):
1. Nemotron + TerminalWorld for the pair (E6). Both models fit on one L40S each, so serve both at once and run both jobs in parallel.
2. TB2 for the pair (E5).
3. TB2 for Qwen3.5-9B (E5).

How to run:
- Run the Harbor client on a Babel CPU node (`run_job.sbatch`) so it can reach the vLLM node directly.
  Override `api_base` to `http://<node>:<port>/v1` in the generated job config, which avoids the SSH-tunnel failures.
- Preemption kills trials with connection errors. Write `scripts/missing_trials.py`: compare a results CSV with
  a task list × trial count, write the missing or errored task IDs to `tasks/<job>_rest.txt` (the same pattern
  as `tasks/e4_deepseek_nemotron_rest.txt`), then rerun. Add a unit test.
- After each job: `collect_results.py` → `results/e5_<model>.csv` / `results/e6_<model>.csv`, then commit.
- Sanity target for E5: Pi et al. report TB2 at about **2.5%** for Qwen3-8B and **13.0%** for Nemotron-Terminal-8B. If we're far off,
  check settings before running more.
- Budget fallback (from the plan): cut TB2 trials 3 → 2 before dropping any model. Qwen3.5-9B on TB2 is the
  first thing to shrink.

### Phase 2: E3 write-up for the Data section (Nov 18–20, in parallel with runs)

`docs/data.md` (also the draft of the report's Data section):
- Sources with pinned revisions: Nemotron-Terminal-Synthetic-Tasks `7e53648e`, TerminalWorld `36454943`
  (verified split), TB2 registry commit `69671fba`, public trajectories (yoonholee).
- Sizes: pool → eligible → sampled; reasons for the 731 Nemotron exclusions (missing `environment/files` or
  required files), counted by category; stratification table (18 strata).
- Runnability from E7 (link P3's table), and the exclusion list agreed in decision 4.
- The spectrum framing: Nemotron (fully LLM-generated) → TerminalWorld (LLM-built from real terminal
  recordings) → TB2 (human-written).
- Who generated each synthetic set (needed for A5): check the generator model in Pi et al. for Nemotron and in the
  TerminalWorld paper.
- Small helper `analysis/data_stats.py` that prints these tables from `tasks/` and `results/e7_sanity_flags.csv`.

### Phase 3: analysis code, written before the data arrives (Nov 18–21)

Build and test both scripts on fake data and on gpt-oss-120b / partial DeepSeek results now. When the runs finish,
the analysis is just re-running them.

Shared loader `analysis/load_results.py`: read any `results/*.csv` in the collector format plus
`tb2_public.csv`, drop error rows, apply the optional exclusion list, return per-(model, task_set, task_id)
pass rate averaged over trials. Check with P4 first; if they already have one for A1, reuse theirs.

**A4: synthetic-training inflation** (`analysis/a4_inflation.py`)
- For each dataset d ∈ {Nemotron, TW, TB2}: p_Q(d), p_NT(d) (task-mean pass rate), gain Δ_d = p_NT − p_Q.
- Main test: difference-in-differences Δ_Nemotron − Δ_TB2 and Δ_Nemotron − Δ_TW (and Δ_TW − Δ_TB2 for the
  spectrum), with **paired bootstrap 95% CIs** (resample tasks within each dataset, 10k reps, both models on
  the same resampled tasks).
- Because the sets differ in difficulty, also report the headroom-normalised gain Δ / (1 − p_Q) and the
  log-odds ratio.
- Per-task paired view: share of tasks where only NT passes vs only Q passes (McNemar on majority vote).
- Breakdown by Nemotron category and difficulty (ties into A3).
- Outputs: `results/a4_inflation.csv`, `figures/a4_gain_by_dataset.pdf` (dot plot with CIs).
- Tests: `tests/test_a4_inflation.py` (known synthetic inputs → known Δ; bootstrap gives a CI of zero width when the data has no variance).

**A5: generator self-preference** (`analysis/a5_self_preference.py`)
- Data: E4 models on Nemotron/TW (P1's CSVs) + `tb2_public.csv`; DeepSeek-V3.2 on Nemotron must be complete
  (P1, still partial).
- Rank of DeepSeek-V3.2 among models on each dataset, and Kendall τ of the full ranking with and without
  DeepSeek. That's a quick read, but a 7-model ranking moves a lot from small changes.
- Main statistic: DeepSeek's **relative score shift** = z-score of its pass rate across models on Nemotron
  minus its z-score on TB2 (also a model+task logistic fit: compare DeepSeek's model effect across datasets).
- Null: compute the same shift for every other model. Self-preference holds only if DeepSeek's shift sits outside
  the others' spread. Bootstrap over tasks for CIs.
- Repeat with TerminalWorld if its generator turns out to be in the model set.
- Outputs: `results/a5_self_preference.csv`, `figures/a5_rank_shift.pdf`.
- Tests: `tests/test_a5_self_preference.py`.

### Phase 4: results, writing, poster (Nov 22–25+)

- [ ] Nov 22–23: run A4/A5 on the final data, check with the clean-task exclusion list, send figures to P4 for
      the headline set.
- [ ] Nov 24: A4/A5 numbers and figures done. Write 1 paragraph each for Main Results (send to P4).
- [ ] Nov 24–25: poster layout (ACL/poster template, panel slots for P1–P4), sort out printing (size, venue,
      deadline for the print shop).
- [ ] After the poster session: Data and Related Work sections in Overleaf (Related Work: Terminal-Bench 2.0,
      Nemotron-Terminal / Terminal-Task-Gen, TerminalWorld, synthetic-benchmark validity, LLM-judge
      self-preference literature).

---

## 4. Files P2 will add

```
configs/models.yaml                       # + qwen3.5-9b, settled 8B output cap
configs/jobs/{tb2,terminalworld,nemotron}__{qwen3-8b,nemotron-terminal-8b}__full.yaml
configs/jobs/tb2__qwen3.5-9b__full.yaml
scripts/missing_trials.py                 # rerun lists after preemption
analysis/load_results.py                  # unless P4 already has one
analysis/data_stats.py
analysis/a4_inflation.py
analysis/a5_self_preference.py
tests/test_missing_trials.py, tests/test_a4_inflation.py, tests/test_a5_self_preference.py
results/e5_*.csv, results/e6_*.csv, results/a4_*.csv, results/a5_*.csv
figures/a4_*.pdf, figures/a5_*.pdf
docs/data.md, docs/e5-e6-runs.md
```

## 5. Risks

| Risk | What we do |
| --- | --- |
| Babel preemption mid-run | Rerun lists via `missing_trials.py`. Run the client on Babel and point it at the node directly (no tunnel) |
| 8B models fail Terminus-2's JSON format or truncate thinking | Smoke tests in Phase 0. Settle the output cap before the full runs. Report error rates per model |
| Nemotron-Terminal-8B was trained on Nemotron tasks, possibly including ones in our sample | Check whether Corpus `task` IDs overlap our 300. If they do, report it: it is part of the inflation effect, not a bug |
| DeepSeek-V3.2 E4 run late (A5 blocked) | Build A5 on gpt-oss-120b + partial DeepSeek now. Help P1 with the DeepSeek run if needed (plan's backup rule) |
| Modal budget | Estimate after the pilot. Cut TB2 trials before models |
