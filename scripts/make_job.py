"""Generate Harbor job configs (configs/jobs/<task_set>__<alias>__<tier>.yaml)
from the shared run config. No turn or timeout limits are set: Terminus-2 defaults and
each task's own timeout apply, to match the public TB2 runs. Agent kwargs in run.yaml
(such as temperature) go to every LLM agent. Models can list `public_sets`
in configs/models.yaml; no job is written for those task sets. API keys never go in configs; pass them with `harbor run --env-file .env`."""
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
        kwargs = dict(agent_cfg.get("kwargs", {}))
        for key in ("api_base", "model_info"):
            if key in model:
                kwargs[key] = model[key]
        agent = {
            "name": agent_cfg["name"],
            "model_name": model["model_name"],
        }
        if kwargs:
            agent["kwargs"] = kwargs
    return {
        "job_name": f"{task_set}__{alias}__{tier}",
        "n_attempts": 1 if tier == "pilot" else run_cfg["trials"][task_set],
        "n_concurrent_trials": run_cfg["n_concurrent_trials"],
        "retry": dict(run_cfg["retry"]),
        "environment": dict(run_cfg["environment"]),
        "agents": [agent],
        "datasets": [{**DATASETS[task_set], "task_names": list(task_ids)}],
    }


def wanted_pairs(models, aliases):
    """(alias, task_set) pairs to run, leaving out sets a model takes from public data."""
    for a in aliases:
        for ts in models[a].get("public_sets", []):
            if ts not in TASK_SETS:
                raise ValueError(f"model {a!r} lists unknown task set {ts!r} in public_sets")
    return [(a, ts) for a in aliases for ts in TASK_SETS
            if ts not in models[a].get("public_sets", [])]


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
    wanted = set(wanted_pairs(models, aliases))
    for alias in aliases:
        if "fireworks_shape" in models[alias]:
            print(f"skipped {alias}: needs a deployment, run scripts/run_fireworks_deployment.py")
            continue
        for task_set in TASK_SETS:
            if (alias, task_set) not in wanted:
                print(f"skipped {task_set}__{alias}: results come from public data")
                continue
            name = f"pilot_{task_set}" if args.tier == "pilot" else task_set
            ids = (ROOT / "tasks" / f"{name}.txt").read_text().split()
            job = build_job(alias, task_set, args.tier, run_cfg, models, ids)
            path = out_dir / f"{job['job_name']}.yaml"
            path.write_text(yaml.safe_dump(job, sort_keys=False))
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
