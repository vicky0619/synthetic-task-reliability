"""Clean the public TB2 trajectories (yoonholee/terminalbench-trajectories) into the
same CSV format as collect_results.py, so public and own runs can be compared directly.

Steps: keep Terminus-2 rows, keep the 89 TB2 tasks in tasks/tb2.txt, map model names to
our aliases, drop duplicate trials (same trial_name), number trials per (model, task),
and turn missing token counts (stored as 0) into empty cells. See docs/e1-settings.md.

Usage:
  hf download yoonholee/terminalbench-trajectories --repo-type dataset --local-dir data/public_tb2
  python scripts/clean_public_tb2.py --inspect data/public_tb2      # check the columns first
  python scripts/clean_public_tb2.py data/public_tb2 --out results/tb2_public.csv

Reading .parquet needs pyarrow (`uv add pyarrow`); .jsonl and .csv need nothing extra."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from collect_results import COLUMNS, ERROR_COLUMNS, _write

ROOT = Path(__file__).resolve().parent.parent

# Our field -> possible column names in the public data (first one present is used).
# trial_name, started_at and input_tokens are confirmed in docs/e1-settings.md; the rest
# are best guesses. If one is wrong, --inspect shows the real names; add them here.
FIELDS = {
    "trial_name": ["trial_name"],
    "trial_id": ["trial_id"],
    "model": ["model", "model_name"],
    "agent": ["agent", "agent_name", "harness", "scaffold"],
    "task": ["task_name", "task_id", "task"],
    "reward": ["reward", "score", "passed", "success", "resolved"],
    "tokens_in": ["input_tokens", "n_input_tokens", "tokens_in"],
    "tokens_out": ["output_tokens", "n_output_tokens", "tokens_out"],
    "duration": ["duration_seconds", "duration", "wall_time"],
    "started_at": ["started_at"],
    "finished_at": ["ended_at", "finished_at"],
    "cost": ["cost_cents", "cost_usd", "cost"],  # cost_cents is converted to dollars
    "exception": ["exception_type", "exception", "error"],
}
REQUIRED = ("trial_name", "model", "agent", "task", "reward")

# Public model name (lowercased) -> our alias. Order matters: first match wins.
MODEL_ALIASES = [
    (r"gpt-oss-120b", "gpt-oss-120b"),
    (r"gpt-oss-20b", "gpt-oss-20b"),
    (r"qwen3-coder-480b", "qwen3-coder-480b"),
    (r"kimi-k2[.-]5", "kimi-k2.5"),
    (r"deepseek-v3[.-]2", "deepseek-v3.2"),
    (r"glm-5(?![.\d])", "glm-5"),  # not glm-5.1
]
TERMINUS_2 = re.compile(r"terminus[-_ ]?2", re.I)


def resolve_columns(available):
    """Map each of our fields to the public column name, or None if absent."""
    found = {f: next((c for c in names if c in available), None) for f, names in FIELDS.items()}
    missing = [f for f in REQUIRED if found[f] is None]
    if missing:
        raise SystemExit(
            f"Cannot find columns for {missing}.\nColumns in the data: {sorted(available)}\n"
            "Add the right names to FIELDS in scripts/clean_public_tb2.py.")
    return found


def model_alias(name):
    low = str(name).lower()
    return next((alias for pat, alias in MODEL_ALIASES if re.search(pat, low)), None)


def _blank(v):
    return v is None or v == "" or (isinstance(v, float) and v != v)  # NaN


def _num(v):
    return None if _blank(v) else float(v)


def _tokens(v):
    """Token count, with 0 treated as missing (glm-5 stores 0 for every row)."""
    n = _num(v)
    return None if n is None or n == 0 else int(n)


def _cost(v, scale):
    """Cost in dollars, with 0 treated as missing (some public rows store 0.0 with no tokens)."""
    n = _num(v)
    return None if n is None or n == 0 else round(n * scale, 6)


def _time(v):
    if _blank(v):
        return None
    if isinstance(v, datetime):
        return v
    return datetime.fromisoformat(str(v).replace("Z", "+00:00"))


def _passed(v):
    if isinstance(v, str):
        v = {"true": 1.0, "false": 0.0}.get(v.strip().lower(), v)
    return int(float(v) >= 1.0)


def _filled(row):
    return sum(not _blank(v) for v in row.values())


def clean(rows, cols, tb2_tasks):
    """rows: dicts keyed by public column names. Returns (rows, errors, report)."""
    get = lambda r, f: r.get(cols[f]) if cols[f] else None  # noqa: E731
    cost_scale = 0.01 if cols["cost"] == "cost_cents" else 1.0
    report = Counter()
    dropped_models = Counter()

    kept = []
    for r in rows:
        report["rows read"] += 1
        if not TERMINUS_2.search(str(get(r, "agent") or "")):
            report["dropped: not Terminus-2"] += 1
            continue
        alias = model_alias(get(r, "model"))
        if alias is None:
            dropped_models[str(get(r, "model"))] += 1
            report["dropped: model not in our set"] += 1
            continue
        task = Path(str(get(r, "task"))).name
        if task not in tb2_tasks:
            report["dropped: task not in tasks/tb2.txt"] += 1
            continue
        kept.append((alias, task, r))

    # Duplicates: same trial_name twice. Keep the copy with more filled fields
    # (the one that has trial_id and started_at).
    by_name = {}
    for alias, task, r in kept:
        name = get(r, "trial_name")
        if name in by_name:
            report["dropped: duplicate trial_name"] += 1
            old = by_name[name][2]
            if str(get(old, "reward")) != str(get(r, "reward")):
                report["warning: duplicates disagree on reward"] += 1
            if _filled(r) <= _filled(old):
                continue
        by_name[name] = (alias, task, r)

    # Number trials per (model, task) by start time, like collect_results.py.
    groups = defaultdict(list)
    for name, (alias, task, r) in by_name.items():
        groups[(alias, task)].append(r)

    out, errors = [], []
    for (alias, task), trials in sorted(groups.items()):
        trials.sort(key=lambda r: (_time(get(r, "started_at")) is None,
                                   _time(get(r, "started_at")) or datetime.min,
                                   str(get(r, "trial_name"))))
        n = 0
        for r in trials:
            if _blank(get(r, "reward")):
                errors.append({"model": alias, "task_set": "tb2", "task_id": task,
                               "exception_type": get(r, "exception") or "NoReward"})
                continue
            n += 1
            wall = _num(get(r, "duration"))
            if wall is None:
                s, e = _time(get(r, "started_at")), _time(get(r, "finished_at"))
                wall = (e - s).total_seconds() if s and e else None
            out.append({
                "model": alias, "task_set": "tb2", "task_id": task, "trial": n,
                "pass": _passed(get(r, "reward")),
                "tokens_in": _tokens(get(r, "tokens_in")),
                "tokens_out": _tokens(get(r, "tokens_out")),
                "wall_time": None if wall is None else round(wall, 1),
                "cost": _cost(get(r, "cost"), cost_scale),
            })
    report["rows written"] = len(out)
    report["errors (no reward)"] = len(errors)
    return out, errors, report, dropped_models


# ---------- reading files ----------

def _files(path):
    path = Path(path)
    if path.is_file():
        return [path]
    files = sorted(p for ext in ("*.parquet", "*.jsonl", "*.json", "*.csv") for p in path.rglob(ext))
    if not files:
        raise SystemExit(f"No .parquet/.jsonl/.json/.csv files under {path}")
    return files


def _columns(f):
    if f.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.ParquetFile(f).schema_arrow.names
    return list(next(_rows(f, None)).keys())


def _rows(f, wanted):
    """Yield dicts from one file, reading only `wanted` columns (None = all)."""
    if f.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise SystemExit("Reading .parquet needs pyarrow: run `uv add pyarrow`.")
        for batch in pq.ParquetFile(f).iter_batches(columns=wanted, batch_size=2000):
            yield from batch.to_pylist()
    elif f.suffix == ".csv":
        with f.open(newline="") as fh:
            yield from csv.DictReader(fh)
    else:  # .jsonl / .json lines
        with f.open() as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def inspect(path):
    agents, terminus_models = Counter(), Counter()
    for f in _files(path):
        try:
            cols = resolve_columns(set(_columns(f)))
        except SystemExit:
            continue
        for r in _rows(f, [cols["agent"], cols["model"]]):
            agents[r[cols["agent"]]] += 1
            if TERMINUS_2.search(str(r[cols["agent"]] or "")):
                terminus_models[r[cols["model"]]] += 1
    _print_columns(path)
    print("\nagents (rows):", dict(agents.most_common()))
    print("\nTerminus-2 models (rows -> our alias):")
    for m, n in terminus_models.most_common():
        print(f"  {m:45s} {n:6d} -> {model_alias(m)}")


def _print_columns(path):
    for f in _files(path):
        cols = _columns(f)
        print(f"== {f}\ncolumns: {cols}")
        small = [c for c in cols if c not in ("steps", "trajectory", "messages")]
        for i, r in enumerate(_rows(f, small)):
            if i == 3:
                break
            print({k: (str(v)[:60] if v is not None else None) for k, v in r.items()})
        try:
            resolved = resolve_columns(set(cols))
            print("our field -> public column:", resolved)
        except SystemExit as e:
            print(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path, help="downloaded dataset file or folder")
    ap.add_argument("--out", type=Path, default=ROOT / "results/tb2_public.csv")
    ap.add_argument("--inspect", action="store_true", help="print columns and 3 rows, then stop")
    args = ap.parse_args()
    if args.inspect:
        return inspect(args.path)

    tb2_tasks = set((ROOT / "tasks/tb2.txt").read_text().split())
    rows, cols = [], None
    for f in _files(args.path):
        file_cols = resolve_columns(set(_columns(f)))
        cols = cols or file_cols
        wanted = [c for c in file_cols.values() if c]
        rows += list(_rows(f, wanted))

    out, errors, report, dropped_models = clean(rows, cols, tb2_tasks)
    _write(args.out, COLUMNS, out)
    _write(args.out.with_suffix(".errors.csv"), ERROR_COLUMNS, errors)

    for k, v in report.items():
        print(f"{k:40s} {v}")
    if dropped_models:
        print("models dropped (not mapped):", dict(dropped_models))
    per = defaultdict(lambda: defaultdict(list))
    for r in out:
        per[r["model"]][r["task_id"]].append(r["pass"])
    print(f"\n{'model':18s} tasks  trials/task  pass rate")
    for m, tasks in sorted(per.items()):
        counts = [len(v) for v in tasks.values()]
        allp = [p for v in tasks.values() for p in v]
        print(f"{m:18s} {len(tasks):5d}  {min(counts)}-{max(counts):<9d}  {sum(allp)/len(allp):.3f}")
    print(f"\nwrote {args.out} and {args.out.with_suffix('.errors.csv')}")


if __name__ == "__main__":
    main()
