"""List tasks that still need trials after a run (preempted servers, connection errors, crashes).

Compares a task list and a trial count with the collector CSV of the job (scripts/collect_results.py).
A task is missing when it has fewer than `--trials` rows with a reward. Tasks whose error rows say the
task itself is broken (build or verifier failures, see BROKEN) are left out by default, because a
rerun will fail the same way.

Usage:
  python scripts/missing_trials.py tasks/nemotron.txt results/e6_qwen3-8b.csv \
      --model qwen3-8b --task-set nemotron --trials 1 --out tasks/rest_nemotron__qwen3-8b.txt
Then make a rerun job and collect it into a second CSV:
  python scripts/make_job.py --tier full --models qwen3-8b --task-sets nemotron \
      --task-list tasks/rest_nemotron__qwen3-8b.txt --suffix=-rerun1
analysis/load_results.py renumbers trials across files, so the rerun adds trials. A rerun job runs the
same trial count for every task, so a plain --out list reruns the full count even for a task that
misses only one trial. With --by-need, the list is split by how many trials each task still needs
(<out stem>.need<N>.txt); make one job per file with `make_job.py --attempts N` to run exactly the
missing trials.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

# Exceptions that come from the task, not from the run. Rerunning does not help.
BROKEN = {"ImageBuildError", "RewardFileNotFoundError", "EnvironmentStartTimeoutError"}


def count_trials(csv_path, model, task_set):
    n = Counter()
    if csv_path.exists():
        with csv_path.open(newline="") as f:
            for r in csv.DictReader(f):
                if r["model"] == model and r["task_set"] == task_set:
                    n[r["task_id"]] += 1
    return n


def broken_tasks(errors_path, model, task_set, broken=BROKEN):
    out = set()
    if errors_path.exists():
        with errors_path.open(newline="") as f:
            for r in csv.DictReader(f):
                if r["model"] == model and r["task_set"] == task_set and r["exception_type"] in broken:
                    out.add(r["task_id"])
    return out


def missing(task_ids, done, trials, skip=frozenset()):
    """{task_id: trials still needed}."""
    return {t: trials - done[t] for t in task_ids if done[t] < trials and t not in skip}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("task_list", type=Path)
    ap.add_argument("results_csv", type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--task-set", required=True)
    ap.add_argument("--trials", type=int, required=True)
    ap.add_argument("--include-broken", action="store_true", help="also rerun build/verifier failures")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--by-need", action="store_true",
                    help="also write <out stem>.need<N>.txt per number of missing trials")
    args = ap.parse_args(argv)
    ids = args.task_list.read_text().split()
    done = count_trials(args.results_csv, args.model, args.task_set)
    skip = frozenset() if args.include_broken else broken_tasks(
        args.results_csv.with_suffix(".errors.csv"), args.model, args.task_set)
    need = missing(ids, done, args.trials, skip)
    print(f"{len(ids)} tasks, {sum(done[t] >= args.trials for t in ids)} complete, "
          f"{len(skip & set(ids))} skipped as broken, {len(need)} need "
          f"{sum(need.values())} more trials")
    if args.out:
        args.out.write_text("".join(f"{t}\n" for t in sorted(need)))
        print(f"wrote {args.out}")
        if args.by_need:
            for p in write_by_need(need, args.out):
                print(f"wrote {p}")
    return need


def write_by_need(need, out):
    """Write one task list per number of missing trials. Returns the paths written."""
    paths = []
    for n in sorted(set(need.values())):
        p = out.with_name(f"{out.stem}.need{n}{out.suffix}")
        p.write_text("".join(f"{t}\n" for t in sorted(t for t, k in need.items() if k == n)))
        paths.append(p)
    return paths


if __name__ == "__main__":
    main()
