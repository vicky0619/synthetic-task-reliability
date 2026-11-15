"""E7: turn non-LLM sanity runs (nop and oracle agents) into one flag row per task.

Reads Harbor trial results (jobs/<task_set>__<agent>__<tier>/<trial>/result.json) directly,
because the collector's error CSV keeps only the exception type, not the phase it happened in.

Flags (a task can have several, joined by ';'):
  build_fail       the environment could not be built or started
  verifier_broken  the verifier wrote no usable reward
  noop_pass        the do-nothing agent passed (tests too loose)
  oracle_fail      the reference solution ran but failed every attempt
  oracle_timeout   the reference solution hit the agent timeout on every attempt
  error            some other exception with no reward
  unverified       no oracle run (Nemotron has no reference solutions) and no other flag
  ok               none of the above

Rerunning failed oracle trials into another job directory (for example
tb2__oracle__sanity-rerun) is supported: attempts are pooled and the best one counts.

Usage:
  python analysis/e7_flags.py jobs/*__sanity* --out results/e7_sanity_flags.csv \
      --rerun-out results/e7_oracle_rerun.txt
"""
import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

COLUMNS = ["task_set", "task_id", "flags", "nop_outcome", "oracle_outcome", "n_nop", "n_oracle",
           "build_seconds", "nop_exception", "oracle_exception"]
AGENTS = ("nop", "oracle")
# Trial phases in the order Harbor runs them: (name, result.json key).
PHASES = [("environment", "environment_setup"), ("agent_setup", "agent_setup"),
          ("agent", "agent_execution"), ("verifier", "verifier")]
# Best first: across repeated attempts the best outcome counts.
OUTCOME_RANK = ["pass", "fail", "timeout", "verifier_error", "error", "build_fail"]
ORACLE_FLAGS = {"fail": "oracle_fail", "timeout": "oracle_timeout", "verifier_error": "verifier_broken",
                "error": "error", "build_fail": "build_fail"}
NOP_FLAGS = {"pass": "noop_pass", "timeout": "error", "verifier_error": "verifier_broken",
             "error": "error", "build_fail": "build_fail"}


def _task_id(d):
    """Task ID as listed in tasks/*.txt (same rule as scripts/collect_results.py)."""
    path = ((d.get("config") or {}).get("task") or {}).get("path")
    return Path(path).name if path else d.get("task_name")


def exception_stage(d):
    """Phase the exception happened in: the phase whose time window holds the exception's
    `occurred_at` (the verifier still runs after an agent timeout), else the last phase
    that started."""
    occurred = (d.get("exception_info") or {}).get("occurred_at")
    stage = None
    for name, key in PHASES:
        timing = d.get(key) or {}
        start, end = timing.get("started_at"), timing.get("finished_at")
        if occurred and start and end and _ts(start) <= _ts(occurred) <= _ts(end):
            return name
        if start:
            stage = name
    return stage


def _ts(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _seconds(timing):
    start, end = (timing or {}).get("started_at"), (timing or {}).get("finished_at")
    if not (start and end):
        return None
    return round((_ts(end) - _ts(start)).total_seconds(), 1)


def trial_outcome(d):
    """Classify one trial: pass, fail, timeout, verifier_error, error or build_fail."""
    exc = d.get("exception_info") or {}
    exc_type = exc.get("exception_type")
    reward = ((d.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    stage = exception_stage(d) if exc_type else None
    if exc_type == "AgentTimeoutError":
        return "timeout"
    if reward is not None:
        return "pass" if reward >= 1.0 else "fail"
    if exc_type and stage == "environment":
        return "build_fail"
    if stage == "verifier" or (exc_type or "").startswith(("RewardFile", "Verifier")):
        return "verifier_error"
    return "error"


def _describe(d):
    exc = d.get("exception_info") or {}
    if not exc.get("exception_type"):
        return ""
    msg = (exc.get("exception_message") or "").strip().splitlines()
    first = msg[0][:200] if msg else ""
    return f"{exc['exception_type']}@{exception_stage(d)}: {first}".rstrip(": ")


def load_trials(job_dirs):
    """Yield (task_set, agent, result dict) for every finished trial."""
    for job_dir in job_dirs:
        task_set, agent, _tier = Path(job_dir).name.split("__")
        if agent not in AGENTS:
            raise ValueError(f"{job_dir}: agent {agent!r} is not one of {AGENTS}")
        for trial_dir in sorted(p for p in Path(job_dir).iterdir() if p.is_dir()):
            try:
                d = json.loads((trial_dir / "result.json").read_text())
            except (OSError, ValueError):
                continue  # unfinished trial
            if d:
                yield task_set, agent, d


def task_flags(nop, oracle):
    """Flags for one task from the best nop and oracle outcomes (None if not run)."""
    flags = []
    if nop is None:
        flags.append("missing_nop")
    elif nop in NOP_FLAGS:
        flags.append(NOP_FLAGS[nop])
    if oracle in ORACLE_FLAGS:
        flags.append(ORACLE_FLAGS[oracle])
    flags = list(dict.fromkeys(flags))  # drop repeats, keep order
    if not flags:
        flags = ["ok"] if oracle == "pass" else ["unverified"]
    return flags


def build_rows(trials):
    by_task = defaultdict(lambda: {a: [] for a in AGENTS})
    for task_set, agent, d in trials:
        by_task[(task_set, _task_id(d))][agent].append(d)
    rows = []
    for (task_set, task_id), runs in sorted(by_task.items()):
        best, example = {}, {}
        for agent in AGENTS:
            ds = sorted(runs[agent], key=lambda d: OUTCOME_RANK.index(trial_outcome(d)))
            best[agent] = trial_outcome(ds[0]) if ds else None
            # Show the exception of the best attempt, or of any attempt if the best has none.
            example[agent] = next((_describe(d) for d in ds if _describe(d)), "") if ds else ""
        builds = [_seconds(d.get("environment_setup")) for a in AGENTS for d in runs[a]
                  if trial_outcome(d) != "build_fail"]
        builds = [b for b in builds if b is not None]
        rows.append({
            "task_set": task_set, "task_id": task_id,
            "flags": ";".join(task_flags(best["nop"], best["oracle"])),
            "nop_outcome": best["nop"] or "", "oracle_outcome": best["oracle"] or "",
            "n_nop": len(runs["nop"]), "n_oracle": len(runs["oracle"]),
            "build_seconds": min(builds) if builds else None,
            "nop_exception": example["nop"], "oracle_exception": example["oracle"],
        })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("job_dirs", nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rerun-out", type=Path,
                    help="write '<task_set> <task_id>' for oracle trials worth one more attempt")
    args = ap.parse_args(argv)
    rows = build_rows(load_trials(args.job_dirs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    counts = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for flag in r["flags"].split(";"):
            counts[r["task_set"]][flag] += 1
    for task_set, c in sorted(counts.items()):
        print(f"{task_set}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    if args.rerun_out:
        rerun = [r for r in rows if r["oracle_outcome"] in ("fail", "timeout", "error")
                 and r["n_oracle"] < 2]
        args.rerun_out.write_text("".join(f"{r['task_set']} {r['task_id']}\n" for r in rerun))
        print(f"{len(rerun)} oracle trials to rerun -> {args.rerun_out}")


if __name__ == "__main__":
    main()
