"""Generate Harbor job configs (configs/jobs/<task_set>__<alias>__<tier>.yaml)
from the shared run config, so limits are identical across models and task sets.
API keys never go in configs; pass them with `harbor run --env-file .env`."""
import argparse
from pathlib import Path

import yaml

TASK_SETS = ("tb2", "terminalworld", "nemotron")
ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "tb2": {"name": "terminal-bench", "version": "2.0"},
    "terminalworld": {"path": "data/tasks/terminalworld"},
    "nemotron": {"path": "data/tasks/nemotron"},
}


def build_job(alias, task_set, tier, run_cfg, models, task_ids):
    if "__" in alias:
        raise ValueError(f"alias must not contain '__': {alias}")
    if task_set not in TASK_SETS:
        raise ValueError(f"unknown task set: {task_set}")
    if tier not in ("pilot", "full"):
        raise ValueError(f"unknown tier: {tier}")
    model = models[alias]
    agent_cfg = run_cfg["agent"]
    if model.get("agent") == "nop":
        agent = {"name": "nop"}
    else:
        kwargs = {"max_turns": agent_cfg["max_turns"]}
        for key in ("api_base", "model_info"):
            if key in model:
                kwargs[key] = model[key]
        agent = {
            "name": agent_cfg["name"],
            "model_name": model["model_name"],
            "override_timeout_sec": agent_cfg["override_timeout_sec"],
            "kwargs": kwargs,
        }
    return {
        "job_name": f"{task_set}__{alias}__{tier}",
        "n_attempts": 1 if tier == "pilot" else run_cfg["trials"][task_set],
        "n_concurrent_trials": run_cfg["n_concurrent_trials"],
        "retry": dict(run_cfg["retry"]),
        "environment": dict(run_cfg["environment"]),
        "agents": [agent],
        "datasets": [{**DATASETS[task_set], "task_names": list(task_ids)}],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tier", required=True, choices=("pilot", "full"))
    p.add_argument("--models", help="comma-separated aliases (default: all)")
    args = p.parse_args()
    run_cfg = yaml.safe_load((ROOT / "configs/run.yaml").read_text())
    models = yaml.safe_load((ROOT / "configs/models.yaml").read_text())
    aliases = args.models.split(",") if args.models else list(models)
    out_dir = ROOT / "configs/jobs"
    out_dir.mkdir(exist_ok=True)
    for alias in aliases:
        for task_set in TASK_SETS:
            name = f"pilot_{task_set}" if args.tier == "pilot" else task_set
            ids = (ROOT / "tasks" / f"{name}.txt").read_text().split()
            job = build_job(alias, task_set, args.tier, run_cfg, models, ids)
            path = out_dir / f"{job['job_name']}.yaml"
            path.write_text(yaml.safe_dump(job, sort_keys=False))
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
