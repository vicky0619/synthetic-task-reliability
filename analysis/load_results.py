"""Load result CSVs (collector format, see scripts/collect_results.py) into per-task pass rates.

Every CSV under results/ that has the collector columns can be loaded, including P4's cleaned
public TB2 file (results/tb2_public.csv). Error rows live in separate *.errors.csv files and are
not read: a trial with no reward is missing, not a fail.

Pass explicit files rather than all of results/: pilot and smoke CSVs repeat the same model and
tasks, and dedupe() would count them as extra trials.

  rows = load_rows(["results/e6_qwen3-8b.csv", "results/tb2_public.csv"])
  rates = task_pass_rates(rows, exclude=exclusions(["tasks/exclude_analysis.txt"]))
  rates[("qwen3-8b", "nemotron")]  -> {task_id: mean pass over trials}
"""
import csv
from collections import defaultdict
from pathlib import Path

REQUIRED = {"model", "task_set", "task_id", "trial", "pass"}
# E7 flags that mean a task cannot measure the agent (see analysis/e7_flags.py).
BAD_FLAGS = {"build_fail", "verifier_broken", "noop_pass", "oracle_fail", "oracle_timeout"}


def load_rows(paths):
    """All result rows from the given CSVs (or directories of CSVs), as dicts with `pass` as int.
    Files ending in .errors.csv or .sail.csv (Sail runs kept only for the sandbox comparison) or
    without the collector columns are skipped."""
    rows = []
    for path in _expand(paths):
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if not REQUIRED <= set(reader.fieldnames or ()):
                continue
            for r in reader:
                r["pass"] = int(r["pass"])
                r["trial"] = int(r["trial"])
                rows.append(r)
    return rows


SKIP_SUFFIXES = (".errors.csv", ".sail.csv")


def _expand(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(q for q in p.glob("*.csv") if not q.name.endswith(SKIP_SUFFIXES))
        elif not p.name.endswith(SKIP_SUFFIXES):
            yield p


def dedupe(rows):
    """Renumber trials 1..n per (model, task_set, task_id) in file order. Rerun CSVs (whose trials
    restart at 1) then add trials instead of clashing with the original run; use
    task_pass_rates(max_trials=...) to cap the count."""
    seen = defaultdict(int)
    out = []
    for r in rows:
        key = (r["model"], r["task_set"], r["task_id"])
        seen[key] += 1
        out.append({**r, "trial": seen[key]})
    return out


def load_exclusions(flags_csv, bad_flags=BAD_FLAGS):
    """{(task_set, task_id)} whose E7 flags include any of `bad_flags`."""
    out = set()
    with open(flags_csv, newline="") as f:
        for r in csv.DictReader(f):
            if set(r["flags"].split(";")) & set(bad_flags):
                out.add((r["task_set"], r["task_id"]))
    return out


def load_task_list(path):
    """{(task_set, task_id)} from a list file with lines '<task_set>/<task_id>  # comment'
    (tasks/exclude_analysis.txt, tasks/tb2_unstable.txt). Blank and '#' lines are ignored."""
    out = set()
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            task_set, task_id = line.split("/", 1)
            out.add((task_set, task_id))
    return out


def exclusions(lists=(), flags_csv=None):
    """Union of the task-list files and (optionally) the E7 flag-based exclusions."""
    out = set()
    for path in lists or ():
        out |= load_task_list(path)
    if flags_csv:
        out |= load_exclusions(flags_csv)
    return frozenset(out)


def task_pass_rates(rows, exclude=frozenset(), max_trials=None):
    """{(model, task_set): {task_id: pass rate over trials}}. `max_trials` keeps trials 1..n only,
    so models with different trial counts can be compared on equal footing."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if (r["task_set"], r["task_id"]) in exclude:
            continue
        if max_trials is not None and r["trial"] > max_trials:
            continue
        acc[(r["model"], r["task_set"])][r["task_id"]].append(r["pass"])
    return {k: {t: sum(v) / len(v) for t, v in tasks.items()} for k, tasks in acc.items()}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")
