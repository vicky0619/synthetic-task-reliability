"""Plan a rerun round for P2's E5/E6 runs: find the trials still missing and write one job per
"trials still needed" count, so a round runs exactly the missing trials.

Counts only the results CSVs it is given, which are collected with `--environment modal`, so trials
from another provider (Sail) never count and their tasks are rerun on Modal.

  uv run python scripts/make_rerun.py rerun2                 # gaps after the first pass
  uv run python scripts/make_rerun.py rerun3 --after rerun2  # gaps after first pass + rerun2

Writes tasks/<round>/<set>__<model>.need<N>.txt and configs/jobs/<set>__<model>__full-<round>-n<N>.yaml
(old files of the same round are replaced). Submit with `ROUND=<round> bash scripts/babel/submit_p2.sh rerun`.
"""
import argparse
from collections import Counter
from pathlib import Path

import yaml

from make_job import build_job
from missing_trials import broken_tasks, count_trials, missing, write_by_need

ROOT = Path(__file__).resolve().parent.parent
# (model alias, task set, results CSV base name)
PAIRS = [
    ("qwen3-8b", "nemotron", "e6_qwen3-8b"),
    ("qwen3-8b", "terminalworld", "e6_qwen3-8b"),
    ("nemotron-terminal-8b", "nemotron", "e6_nemotron-terminal-8b"),
    ("nemotron-terminal-8b", "terminalworld", "e6_nemotron-terminal-8b"),
    ("qwen3-8b", "tb2", "e5_tb2"),
    ("nemotron-terminal-8b", "tb2", "e5_tb2"),
    ("qwen3.5-9b", "tb2", "e5_tb2"),
]


def result_csvs(results_dir, base, after):
    """The first-pass CSV plus one CSV per earlier round that exists."""
    paths = [results_dir / f"{base}.csv"] + [results_dir / f"{base}.{r}.csv" for r in after]
    return [p for p in paths if p.exists()]


def plan_pair(model, task_set, csvs, task_ids, trials):
    """{task_id: trials still needed}, summing trials over all CSVs; broken tasks are skipped."""
    done, skip = Counter(), set()
    for p in csvs:
        done.update(count_trials(p, model, task_set))
        skip |= broken_tasks(p.with_suffix(".errors.csv"), model, task_set)
    return missing(task_ids, done, trials, frozenset(skip))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("round", help="round name, e.g. rerun2 (no '__')")
    ap.add_argument("--after", nargs="*", default=[], help="earlier rounds whose results count")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args(argv)
    run_cfg = yaml.safe_load((ROOT / "configs/run.yaml").read_text())
    models = yaml.safe_load((ROOT / "configs/models.yaml").read_text())
    task_dir, cfg_dir = ROOT / "tasks" / args.round, ROOT / "configs/jobs"
    task_dir.mkdir(parents=True, exist_ok=True)
    for old in [*task_dir.glob("*.txt"), *cfg_dir.glob(f"*__full-{args.round}-n*.yaml")]:
        old.unlink()
    total = 0
    for model, task_set, base in PAIRS:
        csvs = result_csvs(args.results_dir, base, args.after)
        ids = (ROOT / "tasks" / f"{task_set}.txt").read_text().split()
        need = plan_pair(model, task_set, csvs, ids, run_cfg["trials"][task_set])
        total += sum(need.values())
        print(f"{task_set}__{model}: {sum(need.values())} trials on {len(need)} tasks "
              f"(from {', '.join(p.name for p in csvs)})")
        for path in write_by_need(need, task_dir / f"{task_set}__{model}.txt"):
            n = int(path.stem.rsplit(".need", 1)[1])
            job = build_job(model, task_set, "full", run_cfg, models, path.read_text().split(),
                            f"-{args.round}-n{n}", n)
            (cfg_dir / f"{job['job_name']}.yaml").write_text(yaml.safe_dump(job, sort_keys=False))
    print(f"total: {total} trials")


if __name__ == "__main__":
    main()
