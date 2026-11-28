"""A8 helper: print one task's files and, for every trial, the failing tests and the agent's last message.

  python analysis/a8_inspect.py terminalworld tw_8593
  python analysis/a8_inspect.py nemotron medium__scientific_computing_task_2336 --errors 6

Trials come from results/a9_trials.csv (analysis/a9_failures.py); trial folders are looked up under the
job roots (default: data/traj_drive/jobs and jobs). See docs/a8-review.md.
"""
import argparse
import csv
import json
from pathlib import Path


def task_dir(tasks_root, harbor_cache, task_set, task_id):
    if task_set == "tb2":
        hits = sorted(Path(harbor_cache).expanduser().glob(f"*/{task_id}"))
        if hits:
            return hits[0]
    return Path(tasks_root) / task_set / task_id


def show_file(path, limit, out):
    if path.is_file():
        text = path.read_text(errors="replace")
        out.append(f"--- {path.name}")
        out.append(text[:limit] + ("\n...[cut]" if len(text) > limit else ""))


def trial_summary(d, n_errors):
    """Failing tests, the first assertion lines and the agent's last non-empty message for one trial."""
    lines = []
    try:
        tests = json.loads((d / "verifier/ctrf.json").read_text())["results"]["tests"]
        failed = [t["name"].split("::")[-1] for t in tests if t["status"] != "passed"]
        lines.append(f"   failed {len(failed)}/{len(tests)}: {failed}")
    except (OSError, KeyError, ValueError):
        lines.append("   (no ctrf.json)")
    stdout = d / "verifier/test-stdout.txt"
    if stdout.is_file():
        errs = [ln for ln in stdout.read_text(errors="replace").splitlines() if ln.startswith("E ")]
        lines += ["   " + ln[:220] for ln in errs[:n_errors]]
    try:
        steps = json.loads((d / "agent/trajectory.json").read_text())["steps"]
        msgs = [(s.get("message") or "").strip() for s in steps if s.get("source") == "agent"]
        last = next((m for m in reversed(msgs) if m), "")
        lines.append(f"   {len(msgs)} agent steps; last: " + last.replace("\n", " ")[:300])
    except (OSError, KeyError, ValueError):
        lines.append("   (no trajectory.json)")
    return lines


def inspect(task_set, task_id, trials_csv, roots, tasks_root, harbor_cache, n_errors=4, file_limit=5000):
    out = []
    tdir = task_dir(tasks_root, harbor_cache, task_set, task_id)
    out.append(f"===== {task_set}/{task_id} ({tdir})")
    for rel in ("instruction.md", "solution/solve.sh"):
        show_file(tdir / rel, file_limit, out)
    for f in sorted((tdir / "tests").glob("test_*.py")):
        show_file(f, file_limit, out)
    with open(trials_csv, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["task_set"] == task_set and r["task_id"] == task_id]
    for r in rows:
        out.append(f"\n## {r['model']} ({r['source']}) {r['outcome']} steps={r['n_steps']} {r['job']}/{r['trial_name']}")
        if r["source"] != "ours":
            continue
        d = next((Path(x) / r["job"] / r["trial_name"] for x in roots
                  if (Path(x) / r["job"] / r["trial_name"]).is_dir()), None)
        out += trial_summary(d, n_errors) if d else ["   (trial folder not found)"]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task_set")
    ap.add_argument("task_id")
    ap.add_argument("--trials", default="results/a9_trials.csv")
    ap.add_argument("--roots", nargs="+", default=["data/traj_drive/jobs", "jobs"])
    ap.add_argument("--tasks", default="data/tasks")
    ap.add_argument("--harbor-cache", default="~/.cache/harbor/tasks")
    ap.add_argument("--errors", type=int, default=4, help="assertion lines per trial")
    args = ap.parse_args(argv)
    print(inspect(args.task_set, args.task_id, args.trials, args.roots, args.tasks, args.harbor_cache,
                  args.errors))


if __name__ == "__main__":
    main()
