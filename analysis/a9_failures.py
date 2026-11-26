"""A9: failure modes per model and task set.

Every trial gets one outcome:
  pass              reward 1
  wrong_output      reward 0; the agent finished on its own (no exception)
  timeout           reward 0; the agent hit the task's time limit (AgentTimeoutError), tests still ran
  turn_limit        reward 0; the agent ran out of steps (public 2025-11-01 runs only, capped at 200;
                    our runs have no step cap, docs/e1-settings.md)
  no_score_timeout  no reward; the agent timed out and the verifier gave no result
  no_score_env      no reward; the task's environment or verifier broke (image build, no tmux, compose
                    error, agent setup timeout, sandbox out of memory, missing reward file)
  no_score_infra    no reward; our infrastructure failed (Modal spend limit, DNS / connection errors,
                    sandbox shut down). Not a property of the task or the model.
  unknown           anything else

Our runs: read from Harbor job folders (`<task_set>__<model>__<round>/<trial>/result.json`). A task can
appear in a first-pass job and in a rerun job; all scored trials are kept, and unscored attempts are kept
only up to the planned trial count (PLANNED), latest first. This matches the result CSVs: a gap that a
rerun filled is not counted again as a failure.

Public TB2 runs (optional, --public): the HF dataset `yoonholee/terminalbench-trajectories` has no
exception field, so the outcome is inferred:
  timeout     trial duration >= the task's agent timeout (task.toml). Checked on our E5 trials, where the
              truth is known: all 501 timeouts are caught, 8 of 297 other failed-or-passed trials are
              wrongly flagged (see docs/a9-failures.md).
  turn_limit  >= 200 agent steps, for models whose longest trial has exactly 200 (the capped runs)
  else wrong_output.

Usage:
  uv run --with pyarrow python analysis/a9_failures.py data/traj_drive/jobs jobs \
      --public data/public_tb2 --tb2-tasks ~/.cache/harbor/tasks \
      --exclude tasks/exclude_analysis.txt --exclude tasks/tb2_unstable.txt \
      --out results/a9_trials.csv --summary results/a9_summary.csv
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from load_results import exclusions

OUTCOMES = ["pass", "wrong_output", "timeout", "turn_limit",
            "no_score_timeout", "no_score_env", "no_score_infra", "unknown"]
FAILS = ["wrong_output", "timeout", "turn_limit"]  # scored failures
INFRA = {"ResourceExhaustedError", "ConnectionError", "StreamTerminatedError", "ConflictError"}
ENV = {"ImageBuildError", "RuntimeError", "AgentSetupTimeoutError", "EnvironmentStartTimeoutError",
       "SandboxLikelyOutOfMemoryError", "RewardFileNotFoundError", "VerifierTimeoutError",
       "UnicodeDecodeError"}
PLANNED = {"nemotron": 1, "terminalworld": 2, "tb2": 3}
# Job-name parts that mark runs outside the analysed results (setup checks, Sail, E2 calibration).
# `rerun-modal` is Qwen3.5-9B's 5-task TerminalWorld patch, superseded by its full Modal rerun
# (`*__qwen3.5-9b__full-modal`), which is what results/e4_qwen3.5-9b.csv holds.
SKIP_JOBS = ("sail", "__e2", "oracle", "nop", "smoke", "pilot", "rerun1", "rerun-modal")
STEP_CAP = 200
TRIAL_COLUMNS = ["source", "model", "task_set", "task_id", "job", "trial_name", "started_at", "reward",
                 "exception", "outcome", "duration_sec", "timeout_sec", "n_steps", "api_sec_mean"]
SUMMARY_COLUMNS = ["source", "model", "task_set", "n_trials", "n_scored", "n_failed"] + \
    [f"n_{o}" for o in OUTCOMES] + [f"share_{o}" for o in OUTCOMES] + [f"fail_share_{o}" for o in FAILS]


def classify(reward, exception):
    """Outcome of one of our trials from its reward (None if unscored) and exception type."""
    if reward is not None:
        if reward >= 1.0:
            return "pass"
        if exception is None:
            return "wrong_output"
        return "timeout" if exception == "AgentTimeoutError" else "unknown"
    if exception == "AgentTimeoutError":
        return "no_score_timeout"
    if exception in INFRA:
        return "no_score_infra"
    if exception in ENV:
        return "no_score_env"
    return "unknown"


def _ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def read_trial(result_json, job):
    """One trial row from a Harbor result.json. Model and task set come from the job name."""
    r = json.load(open(result_json))
    task_set, model, _ = job.split("__", 2)
    reward = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    exc = (r.get("exception_info") or {}).get("exception_type")
    start, end = _ts(r.get("started_at")), _ts(r.get("finished_at"))
    meta = ((r.get("agent_result") or {}).get("metadata") or {})
    api = meta.get("api_request_times_msec") or []
    trial = os.path.basename(os.path.dirname(result_json))
    # Same rule as scripts/collect_results.py: basename of config.task.path. Not r["task_name"] (a few
    # TerminalWorld tasks carry another name in task.toml) and not the trial folder (Harbor truncates
    # long task names there).
    path = ((r.get("config") or {}).get("task") or {}).get("path")
    task_id = Path(path).name if path else r.get("task_name")
    return {
        "source": "ours", "model": model, "task_set": task_set,
        "task_id": task_id, "job": job, "trial_name": trial,
        "started_at": r.get("started_at") or "", "reward": reward, "exception": exc or "",
        "outcome": classify(reward, exc),
        "duration_sec": round((end - start).total_seconds(), 1) if start and end else None,
        "timeout_sec": None, "n_steps": meta.get("n_episodes"),
        # Mean model response time per step: separates slow serving from long agent loops.
        "api_sec_mean": round(sum(api) / len(api) / 1000, 2) if api else None,
    }


def find_jobs(roots):
    """Job folders named <task_set>__<model>__<round> under the given roots, minus SKIP_JOBS."""
    out = []
    for root in roots:
        for d in sorted(glob.glob(os.path.join(root, "*__*__*"))):
            name = os.path.basename(d)
            if os.path.isdir(d) and name.split("__")[0] in PLANNED and not any(s in name for s in SKIP_JOBS):
                out.append(d)
    return out


def select_trials(trials):
    """All scored trials, plus unscored attempts up to the planned trial count (latest first)."""
    groups = defaultdict(list)
    for t in trials:
        groups[(t["model"], t["task_set"], t["task_id"])].append(t)
    out = []
    for (_, task_set, _), ts in sorted(groups.items()):
        scored = [t for t in ts if t["reward"] is not None]
        unscored = sorted((t for t in ts if t["reward"] is None), key=lambda t: t["started_at"], reverse=True)
        out += scored + unscored[:max(0, PLANNED[task_set] - len(scored))]
    return out


def load_ours(roots):
    trials = []
    for d in find_jobs(roots):
        job = os.path.basename(d)
        trials += [read_trial(p, job) for p in glob.glob(os.path.join(d, "*", "result.json"))]
    return select_trials(trials)


def tb2_timeouts(tasks_root):
    """{task: agent timeout in seconds} from cached TB2 task.toml files."""
    import tomllib
    out = {}
    for p in glob.glob(os.path.join(os.path.expanduser(tasks_root), "*", "*", "task.toml")):
        with open(p, "rb") as f:
            t = tomllib.load(f).get("agent", {}).get("timeout_sec")
        if t:
            out[os.path.basename(os.path.dirname(p))] = float(t)
    return out


def classify_public(reward, duration, timeout, n_steps, capped):
    if reward is not None and reward >= 1:
        return "pass"
    if duration is not None and timeout and duration >= timeout:
        return "timeout"
    if capped and n_steps is not None and n_steps >= STEP_CAP:
        return "turn_limit"
    return "wrong_output"


def load_public(path, timeouts, models):
    """Terminus-2 trials of `models` from the public TB2 parquet files (deduplicated on trial_name)."""
    import pyarrow.parquet as pq
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from clean_public_tb2 import TERMINUS_2, model_alias

    cols = ["task_name", "agent", "model", "reward", "duration_seconds", "trial_name", "started_at", "steps"]
    rows, seen = [], set()
    for r in pq.read_table(path, columns=cols).to_pylist():
        alias = model_alias(r["model"])
        if alias not in models or not TERMINUS_2.search(r["agent"] or "") or r["trial_name"] in seen:
            continue
        seen.add(r["trial_name"])
        steps = json.loads(r["steps"]) if r["steps"] else None
        rows.append({"source": "public", "model": alias, "task_set": "tb2", "task_id": r["task_name"],
                     "job": "public", "trial_name": r["trial_name"], "started_at": r["started_at"] or "",
                     "reward": r["reward"], "exception": "", "duration_sec": r["duration_seconds"],
                     "timeout_sec": timeouts.get(r["task_name"]),
                     "n_steps": sum(s.get("src") == "agent" for s in steps) if steps else None})
    max_steps = defaultdict(int)
    for r in rows:
        max_steps[r["model"]] = max(max_steps[r["model"]], r["n_steps"] or 0)
    for r in rows:
        r["outcome"] = classify_public(r["reward"], r["duration_sec"], r["timeout_sec"], r["n_steps"],
                                       capped=max_steps[r["model"]] == STEP_CAP)
    return rows


def summarize(trials):
    groups = defaultdict(Counter)
    for t in trials:
        groups[(t["source"], t["model"], t["task_set"])][t["outcome"]] += 1
    out = []
    for (source, model, task_set), c in sorted(groups.items()):
        n = sum(c.values())
        failed = sum(c[o] for o in FAILS)
        row = {"source": source, "model": model, "task_set": task_set, "n_trials": n,
               "n_scored": c["pass"] + failed, "n_failed": failed}
        for o in OUTCOMES:
            row[f"n_{o}"] = c[o]
            row[f"share_{o}"] = c[o] / n
        for o in FAILS:
            row[f"fail_share_{o}"] = c[o] / failed if failed else None
        out.append(row)
    return out


def _fmt(v):
    if isinstance(v, float):
        return round(v, 4)
    return "" if v is None else v


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows({k: _fmt(r.get(k)) for k in columns} for r in rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("roots", nargs="+", help="folders holding Harbor job folders")
    ap.add_argument("--public", help="folder or file with the public TB2 parquet data")
    ap.add_argument("--public-models", default="deepseek-v3.2,gpt-oss-120b,gpt-oss-20b")
    ap.add_argument("--tb2-tasks", default="~/.cache/harbor/tasks", help="cached TB2 tasks (for timeouts)")
    ap.add_argument("--exclude", action="append", default=[], help="task list file to drop (repeatable)")
    ap.add_argument("--out", type=Path, required=True, help="per-trial CSV")
    ap.add_argument("--summary", type=Path, required=True, help="per model and task set CSV")
    args = ap.parse_args(argv)

    trials = load_ours(args.roots)
    if args.public:
        trials += load_public(args.public, tb2_timeouts(args.tb2_tasks), set(args.public_models.split(",")))
    drop = exclusions(args.exclude)
    kept = [t for t in trials if (t["task_set"], t["task_id"]) not in drop]
    write_csv(args.out, TRIAL_COLUMNS, kept)
    summary = summarize(kept)
    write_csv(args.summary, SUMMARY_COLUMNS, summary)
    print(f"{len(trials)} trials, {len(trials) - len(kept)} on excluded tasks dropped")
    for r in summary:
        print(f"{r['source']:6} {r['model']:21} {r['task_set']:13} n {r['n_trials']:4}  "
              + "  ".join(f"{o} {r[f'share_{o}']:.2f}" for o in OUTCOMES if r[f"n_{o}"]))


if __name__ == "__main__":
    main()
