"""Collect Harbor trial results (jobs/<job>/<trial>/result.json) into summary CSVs.

Reads raw JSON rather than Harbor's models so partly written results still work.
Job directories are named <task_set>__<alias>__<tier> (see make_job.py)."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

COLUMNS = ["model", "task_set", "task_id", "trial", "pass", "tokens_in", "tokens_out", "wall_time", "cost"]
ERROR_COLUMNS = ["model", "task_set", "task_id", "exception_type"]


def _load(path):
    """Return the parsed trial result, or None if missing, unreadable, or empty."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data or None


def _time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None


def _task_id(d):
    """Task ID as listed in tasks/*.txt: basename of config.task.path, else task_name."""
    path = ((d.get("config") or {}).get("task") or {}).get("path")
    return Path(path).name if path else d.get("task_name")


def job_environment(job_dir: Path):
    """Sandbox provider a job ran on (environment.type in its saved config.json), or None."""
    cfg = _load(job_dir / "config.json") or {}
    return (cfg.get("environment") or {}).get("type")


def collect_job(job_dir: Path):
    task_set, model, _tier = job_dir.name.split("__")
    results, unfinished = [], 0
    for trial_dir in sorted(p for p in job_dir.iterdir() if p.is_dir()):
        data = _load(trial_dir / "result.json")
        if data is None:
            unfinished += 1
        else:
            results.append(data)

    def start_key(d):
        t = _time(d.get("started_at"))
        return (t is None, t.timestamp() if t else 0)

    rows, errors, seen = [], [], {}
    for d in sorted(results, key=start_key):
        task = _task_id(d)
        rewards = (d.get("verifier_result") or {}).get("rewards") or {}
        if rewards.get("reward") is None:
            exc = (d.get("exception_info") or {}).get("exception_type") or "NoReward"
            errors.append({"model": model, "task_set": task_set, "task_id": task, "exception_type": exc})
            continue
        seen[task] = seen.get(task, 0) + 1
        agent = d.get("agent_result") or {}
        start, end = _time(d.get("started_at")), _time(d.get("finished_at"))
        rows.append({
            "model": model, "task_set": task_set, "task_id": task, "trial": seen[task],
            "pass": int(rewards["reward"] >= 1.0),
            "tokens_in": agent.get("n_input_tokens"), "tokens_out": agent.get("n_output_tokens"),
            "wall_time": round((end - start).total_seconds(), 1) if start and end else None,
            "cost": agent.get("cost_usd"),
        })
    return rows, errors, unfinished


def _write(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)  # None is written as an empty cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dirs", nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--environment", help="only jobs that ran on this sandbox provider (e.g. modal)")
    args = ap.parse_args()
    all_rows, all_errors = [], []
    for job_dir in args.job_dirs:
        env = job_environment(job_dir)
        if args.environment and env != args.environment:
            print(f"{job_dir.name}: skipped, ran on {env}, not {args.environment}")
            continue
        rows, errors, unfinished = collect_job(job_dir)
        all_rows += rows
        all_errors += errors
        print(f"{job_dir.name}: {len(rows)} rows, {len(errors)} errors, {unfinished} unfinished")
    _write(args.out, COLUMNS, all_rows)
    _write(args.out.with_suffix(".errors.csv"), ERROR_COLUMNS, all_errors)


if __name__ == "__main__":
    main()
