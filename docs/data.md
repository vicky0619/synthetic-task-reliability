# Data (E3): sources, sizes and sampling

Draft for the report's Data section. Tables: `docs/data_tables.md` (regenerate with
`uv run python analysis/data_stats.py > docs/data_tables.md`).

## The spectrum of human grounding

| Set | How tasks are made | Source (pinned) | Pool | Sample |
| --- | --- | --- | --- | --- |
| Nemotron (Terminal-Corpus, skill-based) | Fully LLM-generated from a taxonomy of terminal skills; teacher model **DeepSeek-V3.2** (Pi et al. 2026, arXiv 2602.21193) | `nvidia/Nemotron-Terminal-Synthetic-Tasks` @ `7e53648e`, `skill_based/easy.tar.gz` + `skill_based/medium_shard2.tar.gz` | eligible tasks in those two archives (731 excluded, see below) | 300, stratified |
| TerminalWorld (Verified) | LLM-built from real human terminal recordings, then verified | `terminalworld/TerminalWorld` @ `36454943`, `splits/verified.txt` | Verified split | 100, simple random |
| Terminal-Bench 2.0 | Human-written | Harbor registry `terminal-bench@2.0`, task commit `69671fba` | 89 | all 89 |
| Public TB2 trajectories | Terminus-2 runs of 6 models | `yoonholee/terminalbench-trajectories`, cleaned by `scripts/clean_public_tb2.py` (P4) | — | 2,716 trials |

All samples use seed 11768 (`scripts/sample_tasks.py`). Pilot lists (10 per set) are drawn from each sample with the same seed.

## Nemotron sampling

- Stratified over 18 strata, difficulty {easy, medium} × 9 categories. Quota is 300/18 ≈ 16.7 per stratum,
  with the 12 remainder slots assigned to random strata (16 or 17 tasks each, 150 easy / 150 medium).
- A task is eligible only if it ships `instruction.md`, `task.toml`, `tests/test.sh`,
  `tests/test_outputs.py`, `environment/Dockerfile` and at least one file in `environment/files/`. 731 tasks fail this
  check (mostly medium `file_operations` and `scientific_computing`, and `dependency_management`).
- `model_training` and `system_administration` (medium only) and the `mixed` tier are not in the two archives we sample from.
- **Skill-based vs adapted.** The plan called for both Nemotron streams. Only the skill-based stream is released as runnable
  tasks. The adapted stream (`Nemotron-Terminal-Corpus/dataset_adapters/{code,math,swe}`, about 226k rows) has only
  trajectories, with no environment or tests. So the Nemotron subset analysis (A3) splits by difficulty and category instead.
  This goes in Limitations.
- No reference solutions: Nemotron's `solution/` folders are empty, so the oracle check (E7) can't run there.

## Runnability and task quality (E7, P3)

See `docs/e7-sanity.md`. Summary: TB2 78/89 ok (9 oracle_fail, 2 oracle_timeout); TerminalWorld 71/100 ok
(6 build_fail, 23 oracle_fail); Nemotron 265 unverified, 34 `verifier_broken` (every `dependency_management`
task: the shared `test.sh` needs `pip`, which those images don't have), 1 `noop_pass`.

Analysis convention (agreed with P3's recommendations; list updated by P3 on `p3/analysis`, adopted on `p2`
2026-11-25): every analysis drops the 44 tasks in `tasks/exclude_analysis.txt`:

- 34 Nemotron `dependency_management` tasks (`verifier_broken`: the reward depends on `pip` being left installed)
- 1 Nemotron `noop_pass` task
- 6 TerminalWorld tasks whose image does not build (`build_fail`)
- 1 TerminalWorld task where the Terminus-2 setup times out (`terminus_setup_timeout`)
- 2 TerminalWorld tasks whose image has no `tmux`, so the Terminus-2 agent cannot run (`terminus_no_tmux`)

That leaves **Nemotron 265, TerminalWorld 91, TB2 89**. The earlier 55-task list also dropped 15 TerminalWorld
tasks whose reference solution needs privileges the Modal sandbox lacks. They are back in because agents
pass many of them; the list only drops tasks where no agent can get a reward or where a pass means
nothing. Tasks whose reference solution fails (23 TerminalWorld, 11 TB2) stay in, flagged for A7 and A8.
On TB2, 11 tasks broke after the public runs (dependency drift, sandbox limits; `tasks/tb2_unstable.txt`).
Wherever our runs are compared with public runs, TB2 uses the **78 stable tasks**. Trials with no reward
(build or infrastructure errors) count as missing, not as fails. With all 34 `dependency_management`
tasks gone, the Nemotron category comparison has 8 categories, not 9.

## Training-data overlap (to check)

Nemotron-Terminal-8B was fine-tuned on Terminal-Corpus trajectories, which come from the same skill-based task generator.
Check whether the `task` field in the Corpus overlaps our 300 task IDs. If it does, that overlap is part of the
inflation A4 measures, and we report it.
