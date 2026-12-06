# P2 implementation plan: data and training effects

Owner: P2. Branch: `p2`, cut from `week1-pilot` (which has P3's E7 work merged) with `p4-clean-public-tb2`
merged in for `results/tb2_public.csv`. Written 2026-11-16, updated the same day after team comments.

P2 scope (from the experiment plan): E3, E5, E6, the Data section write-up, A4 and A5, plus **helping P1 with
E4 DeepSeek-V3.2 (Nemotron, the remaining tasks)**. Report sections: Data and Related Work. Poster: layout and printing.

Deadlines: E5 and E6 runs by **Nov 21**, A4 and A5 by **Nov 24**, poster draft by Nov 25.

Run commands: **`docs/e5-e6-runs.md`**.

---

## Status (2026-11-16)

Done on `p2` (105 tests pass):
- Matched-pair settings (40,960 context, the eval setting of Pi et al. 2026), `qwen3.5-9b` added.
- Job configs: smoke / pilot / full for the pair on all three sets; `qwen3.5-9b` and (optional) `qwen3-coder-30b` on TB2.
- `scripts/babel/run_with_vllm.sbatch`: vLLM and Harbor on one Babel GPU node, survives preemption by resuming.
  Also `scripts/set_api_base.py`, `scripts/missing_trials.py`, and `make_job.py --task-sets/--task-list/--suffix`.
- `analysis/{load_results,a4_inflation,a5_self_preference,data_stats}.py` with tests.
- P3's E7 recommendations as task lists: `tasks/exclude_analysis.txt`, `tasks/tb2_unstable.txt`.
- `docs/data.md`, `docs/data_tables.md`.

Next: Fireworks key, then the DeepSeek Nemotron run; smoke → pilot → full E5/E6; A4/A5 on real data; figures.

**Update 2026-11-21:** E5/E6 runs, A4, A5 and their figures are done (`week1-pilot` merged in for every E4 model).
Findings: `results/a4_a5_findings.md`; tables: `results/a4_a5_tables.md`; figures: `figures/a4_*.png`, `figures/a5_*.png`.

---

## 1. Team updates and what they change (2026-11-16)

| From | Update | Effect on P2 | Done |
| --- | --- | --- | --- |
| P1 | E4 model list: keep **DeepSeek-V3.2** (paid Fireworks deployment, synthetic sets only, TB2 from public data); replace **Kimi K2.5 with gpt-oss-120b**; add **GLM-5** only if credit is left; small models run free on Babel | A5 null set is now gpt-oss-120b, gpt-oss-20b, qwen3.5-9b, qwen3-8b (+ glm-5 if run). The TB2 side of every model comes from public data or our E5. **Gap:** `qwen3-coder-30b` (if P1 runs it in E4) has no TB2 numbers anywhere, so it can't be used in A1 or A5 unless someone runs it on TB2 (see decision 5) | A5 picks models automatically, leaves out `nemotron-terminal-8b` (see A5) |
| P1 | P2 runs **DeepSeek-V3.2 on the remaining Nemotron tasks** with own Fireworks credit (≤ $96) | New task for P2. We're on Babel, so the run goes through `run_job.sbatch` instead of a laptop (no sleep risk) | `tasks/e4_deepseek_nemotron_rest_analysed.txt` (194 tasks, see decision 6); commands in `docs/e5-e6-runs.md` |
| P4 | Public TB2 cleaning pushed (`p4-clean-public-tb2`) | Already merged into `p2`, no conflicts. When `p2` is merged, P4's commit comes along; merge P4's branch first or together | — |
| P3 | E7 merged: some oracles fail because of Modal permissions; some Docker builds fail | Adopted P3's recommendations as the **main analysis convention** (replaces my earlier "all tasks = main"): drop the 56 tasks in `tasks/exclude_analysis.txt` everywhere; on TB2, report all 89 **and** the 78 stable tasks, and use the 78 whenever our runs meet public runs (A5) | `--exclude` option on A4/A5, lists committed |

---

## 2. Decisions

Settled:
- **Adapted Nemotron subset dropped** (my option a). Only skill-based tasks are released as runnable tasks;
  the adapted stream is trajectories only. A3 splits Nemotron by difficulty and category instead. Pending team OK, written up in `docs/data.md`.
- **Matched-pair settings:** 40,960 context for both 8B models (Pi et al.'s eval setting), same everything else.
- **Qwen3.5-9B:** P2 serves it for E5 (TB2). P1 runs it on the synthetic sets for E4 (P1 runs small models on Babel).
- **Analysis exclusions (P3):** `tasks/exclude_analysis.txt` dropped everywhere: 34 Nemotron
  `dependency_management` (verifier needs `pip`), 1 Nemotron noop_pass, 6 TW build_fail, 15 TW sandbox-limited oracles.
  The 8 other TW oracle_fail tasks stay in but are flagged (for A7/A8). `tasks/tb2_unstable.txt` (11 TB2 tasks broken since the public runs) is
  dropped whenever our TB2 runs are compared with public runs.
  Sizes after dropping: Nemotron 265, TW 79, TB2 89 (or 78).

Open (bring to sync):
5. **qwen3-coder-30b on TB2?** If P1 keeps it in E4, it needs TB2 for A1/A5. It's free on Babel (2 L40S), about 267 trials,
   about $15–30 Modal. Config ready: `configs/jobs/tb2__qwen3-coder-30b__full.yaml`. Otherwise drop it from E4.
6. **DeepSeek Nemotron rest: 224 or 194 tasks?** 30 of the 224 are in `exclude_analysis.txt` (never analysed).
   Running 194 saves about 13% of the deployment time. gpt-oss-120b ran all 300, which doesn't matter since the 30 are dropped
   for every model. Recommend 194; confirm with P1.
7. **A4 TB2 subset:** both models run on our Modal setup, so drift hits them equally. Main A4 = all 89 TB2 tasks,
   78-task version as a check. (A5 uses 78, since it mixes public and our runs.)

---

## 3. Work plan

### Phase 0: setup (Nov 16–17)

- [x] `p2` branch, P4 merged, settings, configs, Babel runner, analysis code, exclusion lists.
- [x] Storage: `data/` and `jobs/` are symlinks into `/data/user_data/$USER/str/` (home is 91% full); `.gitignore` updated.
- [ ] `.env`: `FIREWORKS_AI_API_KEY` (needed for the DeepSeek run). Modal is already logged in via `~/.modal.toml`.
- [x] `scripts/prepare_tasks.py` on a compute node → `data/tasks/{nemotron,terminalworld}`.
- [ ] Smoke tests: pair on 3 sets, qwen3.5-9b on TB2 (`configs/jobs/*__pilot-smoke.yaml`).
- [x] ~~Pilot~~ skipped (it would repeat ~3% of the cost): budget is checked from the first hour of the full run instead (`docs/e5-e6-runs.md`, Step 2).

### Phase 1: runs (Nov 17–21)

| Job | Exp | Where | Tasks × trials | Trials | Cost |
| --- | --- | --- | --- | --- | --- |
| DeepSeek-V3.2 × Nemotron rest | E4 (for P1) | Fireworks deployment + Modal, client on Babel CPU | 194 × 1 | 194 | ≤ $96 Fireworks (90 min cap) + a few $ Modal |
| Nemotron × pair | E6 | Babel GPU + Modal | 300 × 1 × 2 | 600 | Modal only |
| TerminalWorld × pair | E6 | Babel GPU + Modal | 100 × 2 × 2 | 400 | Modal only |
| TB2 × pair + qwen3.5-9b | E5 | Babel GPU + Modal | 89 × 3 × 3 | 801 | Modal only |
| (optional) TB2 × qwen3-coder-30b | E5+ | Babel 2 GPU + Modal | 89 × 3 | 267 | Modal only |

Modal estimate: about $0.13 per sandbox-hour (E7); 1,801 trials at 20–45 min ≈ **$80–170**.

Order: DeepSeek run first (P1 and A5 are waiting on it; it's short), in parallel with the E6 pair jobs; then E5.
Analyses drop the 56 excluded tasks, but we still run them in E5/E6 so all models have the same task lists (cheap, and it keeps the option open).

- After each job: `collect_results.py` → `results/e5_tb2.csv`, `results/e6_<model>.csv`; send the DeepSeek CSVs to P1 and commit them.
- Gaps: `missing_trials.py` → `make_job.py --task-list ... --suffix=-rerun1` → rerun → collect into a second CSV.
- Sanity target for E5: TB2 ≈ 2.5% (Qwen3-8B), 13.0% (Nemotron-Terminal-8B), from Pi et al. Table 3.
- Budget fallback: cut TB2 trials 3 → 2 before cutting a model; `qwen3.5-9b` goes first.

### Phase 2: E3 Data section (Nov 18–20)

- [x] `docs/data.md` draft: sources and revisions, sampling, exclusions, spectrum framing, generator (DeepSeek-V3.2).
- [x] `analysis/data_stats.py` → `docs/data_tables.md`.
- [ ] TerminalWorld paper: which LLM built the tasks (if it's one of our models, repeat A5 on TW).
- [ ] Overlap check: Nemotron-Terminal-Corpus `task` field vs our 300 Nemotron IDs (affects how A4 is read).

### Phase 3: analysis (code done; run when data lands)

**A4: synthetic-training inflation** (`analysis/a4_inflation.py`): gain of Nemotron-Terminal-8B over Qwen3-8B per set, the difference in
gains (Nemotron − TB2, Nemotron − TW, TW − TB2), paired task bootstrap CIs, headroom-normalised gain, log-odds,
McNemar, per category and difficulty. Main = `--exclude tasks/exclude_analysis.txt`; check = also `--exclude tasks/tb2_unstable.txt`.

**A5: generator self-preference** (`analysis/a5_self_preference.py`): on tasks every model shares, DeepSeek-V3.2's
z-score and relative-log-odds shift (Nemotron − TB2, TW − TB2), compared with every other model's shift; bootstrap CIs.
TB2 = public runs + our E5, restricted to the 78 stable tasks. Left out by default: `nemotron-terminal-8b` (trained on
DeepSeek-generated trajectories, so its Nemotron advantage is the A4 effect) and the non-LLM agents.
Needs ≥ 3 models with all three sets: DeepSeek (after our run + P3's TW run), gpt-oss-120b (done), plus P1's Babel models and our pair.

- [x] Figures (`analysis/a4_a5_plots.py`): `figures/a4_gain_by_set.png`, `figures/a4_nemotron_strata.png`,
  `figures/a5_pass_rate_by_set.png`, `figures/a5_shift_vs_tb2.png`. A5 uses the relative-log-odds shift, not rank:
  DeepSeek-V3.2 is 1st on every set, so its rank can't move.

### Phase 4: results, writing, poster (Nov 22–25+)

- [x] Nov 21: final A4/A5 runs and figures (`results/a4_a5_findings.md`).
- [ ] Nov 24: one paragraph each for Main Results.
- [ ] Nov 24–25: poster layout and printing.
- [ ] After the poster session: Data and Related Work in Overleaf.

---

## 4. Risks

| Risk | What we do |
| --- | --- |
| Babel preemption | `run_with_vllm.sbatch` requeues and resumes; leftover gaps via `missing_trials.py` |
| Babel CPU job preempted during the DeepSeek run | The deployment scales to zero after 5 idle min, but **run `--cleanup` and check the Fireworks dashboard** after any abnormal end. Use our group's `msp-cpu` partition (less contention) |
| 8B models fail Terminus-2's JSON format | Smoke tests first; report error rates per model |
| Nemotron-Terminal-8B trained on tasks in our sample | Overlap check (Phase 2); if they overlap, it's part of the inflation effect |
| A5 has too few models | Our pair + qwen3.5-9b give TB2 via E5; P1's Babel models give the synthetic sets. Minimum 3 including DeepSeek |
| Modal budget | Pilot estimate first; cut TB2 trials before models |
