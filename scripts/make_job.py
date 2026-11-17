"""Generate Harbor job configs (configs/jobs/<task_set>__<alias>__<tier>.yaml)
from the shared run config. No turn or timeout limits are set: Terminus-2 defaults and
each task's own timeout apply, to match the public TB2 runs. Agent kwargs in run.yaml
(such as temperature) go to every LLM agent. Models can list `public_sets`
in configs/models.yaml; no job is written for those task sets. Non-LLM agents (nop, oracle)
can list `task_sets` to run only on those sets (oracle needs reference solutions). The
`sanity` tier (E7) runs the full task lists once per task. API keys never go in configs; pass them with `harbor run --env-file .env`."""
import argparse
from pathlib import Path

import yaml

TASK_SETS = ("tb2", "terminalworld", "nemotron")
TIERS = ("pilot", "full", "sanity")
NON_LLM_AGENTS = ("nop", "oracle")
ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "tb2": {"name": "terminal-bench", "version": "2.0"},
    "terminalworld": {"path": "data/tasks/terminalworld"},
    "nemotron": {"path": "data/tasks/nemotron"},
}


def build_job(alias, task_set, tier, run_cfg, models, task_ids, suffix="", attempts=None):
    """attempts overrides the trial count per task (used by reruns that need fewer trials)."""
    if "__" in alias:
        raise ValueError(f"alias must not contain '__': {alias}")
    if task_set not in TASK_SETS:
        raise ValueError(f"unknown task set: {task_set}")
    if tier not in TIERS:
        raise ValueError(f"unknown tier: {tier}")
    if "__" in suffix:
        raise ValueError(f"suffix must not contain '__': {suffix}")
    model = models[alias]
    agent_cfg = run_cfg["agent"]
    if model.get("agent") in NON_LLM_AGENTS:
        agent = {"name": model["agent"]}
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
        "job_name": f"{task_set}__{alias}__{tier}{suffix}",
        "n_attempts": attempts or (run_cfg["trials"][task_set] if tier == "full" else 1),
        "n_concurrent_trials": run_cfg["n_concurrent_trials"],
        "retry": dict(run_cfg["retry"]),
        "environment": dict(run_cfg["environment"]),
        "agents": [agent],
        "datasets": [{**DATASETS[task_set], "task_names": list(task_ids)}],
    }


def skipped_sets(alias, model):
    """Task sets with no job for this model: sets taken from public data, plus sets outside
    `task_sets` when the model lists them."""
    for key in ("public_sets", "task_sets"):
        for ts in model.get(key, []):
            if ts not in TASK_SETS:
                raise ValueError(f"model {alias!r} lists unknown task set {ts!r} in {key}")
    own = model.get("task_sets", TASK_SETS)
    return {ts for ts in TASK_SETS if ts in model.get("public_sets", []) or ts not in own}


def wanted_pairs(models, aliases):
    """(alias, task_set) pairs to run, leaving out sets a model skips (see skipped_sets)."""
    skipped = {a: skipped_sets(a, models[a]) for a in aliases}
    return [(a, ts) for a in aliases for ts in TASK_SETS if ts not in skipped[a]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tier", required=True, choices=TIERS)
    p.add_argument("--models", help="comma-separated aliases (default: all)")
    p.add_argument("--task-sets", help="comma-separated task sets (default: all)")
    p.add_argument("--task-list", type=Path,
                   help="run these task IDs instead of tasks/<set>.txt (needs one task set)")
    p.add_argument("--suffix", default="", help="appended to the tier in the job name, e.g. -rerun1 (write as --suffix=-rerun1)")
    p.add_argument("--attempts", type=int,
                   help="trials per task instead of the tier's count (reruns, see scripts/missing_trials.py --by-need)")
    args = p.parse_args()
    task_sets = args.task_sets.split(",") if args.task_sets else list(TASK_SETS)
    if args.task_list and len(task_sets) != 1:
        p.error("--task-list needs exactly one --task-sets value")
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
        for task_set in task_sets:
            if (alias, task_set) not in wanted:
                print(f"skipped {task_set}__{alias}: public data or not in task_sets")
                continue
            name = f"pilot_{task_set}" if args.tier == "pilot" else task_set
            ids = (args.task_list or ROOT / "tasks" / f"{name}.txt").read_text().split()
            job = build_job(alias, task_set, args.tier, run_cfg, models, ids, args.suffix, args.attempts)
            path = out_dir / f"{job['job_name']}.yaml"
            path.write_text(yaml.safe_dump(job, sort_keys=False))
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
