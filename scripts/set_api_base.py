"""Point the LLM agent of a Harbor job config at another api_base (used by run_with_vllm.sbatch).

Works on a generated job YAML (configs/jobs/*.yaml), on one saved config.json, or on a whole job
directory (--job-dir). Resuming needs the job directory form: `harbor job resume` compares every
finished trial's own config.json with the job config, so after vLLM comes back on a new port the
job config, all trial configs and lock.json (which records each planned trial's agent kwargs)
must be changed together, or resume fails with "Existing trial config does not match planned job
config" or "already has a lock.json that does not match the resolved job lock". Only agents that already have an
api_base (Babel-served models) are changed.

  python scripts/set_api_base.py configs/jobs/nemotron__qwen3-8b__full.yaml http://localhost:8123/v1 \
      --out logs/nemotron__qwen3-8b__full.yaml      # prints the job name
  python scripts/set_api_base.py --job-dir jobs/nemotron__qwen3-8b__full http://localhost:8123/v1
"""
import argparse
import json
from pathlib import Path

import yaml


def _agents(cfg):
    """Agent dicts in a job config (`agents` list) or a trial config (single `agent`)."""
    if isinstance(cfg.get("agent"), dict):
        return [cfg["agent"]]
    return cfg.get("agents") or []


def set_api_base(cfg, url):
    """Return the number of agents changed."""
    n = 0
    for agent in _agents(cfg):
        kwargs = agent.get("kwargs") or {}
        if "api_base" in kwargs:
            kwargs["api_base"] = url
            n += 1
    return n


def rewrite_file(path, url, out=None):
    is_json = path.suffix == ".json"
    text = path.read_text()
    cfg = json.loads(text) if is_json else yaml.safe_load(text)
    n = set_api_base(cfg, url)
    if n:
        out = out or path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(cfg, indent=2) if is_json else yaml.safe_dump(cfg, sort_keys=False))
    return cfg, n


def rewrite_lock(path, url):
    """Rewrite api_base in every planned trial of a Harbor lock.json. Returns trials changed."""
    if not path.exists():
        return 0
    lock = json.loads(path.read_text())
    n = sum(set_api_base(t, url) for t in lock.get("trials") or [])
    if n:
        path.write_text(json.dumps(lock, indent=4))
    return n


def rewrite_job_dir(job_dir, url):
    """Rewrite the job config.json, every trial's config.json and lock.json.

    Returns (job changed, trials changed, lock trials changed)."""
    _, n_job = rewrite_file(job_dir / "config.json", url)
    n_trials = sum(rewrite_file(p, url)[1] > 0 for p in sorted(job_dir.glob("*/config.json")))
    n_lock = rewrite_lock(job_dir / "lock.json", url)
    return n_job, n_trials, n_lock


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path, nargs="?", help="job YAML or config.json")
    ap.add_argument("url")
    ap.add_argument("--out", type=Path, help="write here instead of in place")
    ap.add_argument("--job-dir", type=Path, help="rewrite a job directory (job + trial configs)")
    args = ap.parse_args(argv)
    if args.job_dir:
        n_job, n_trials, n_lock = rewrite_job_dir(args.job_dir, args.url)
        if not n_job:
            raise SystemExit(f"{args.job_dir}/config.json: no agent with an api_base")
        print(f"{args.job_dir.name}: job config, {n_trials} trial configs and {n_lock} lock trials -> {args.url}")
        return
    if args.config is None:
        ap.error("give a config file or --job-dir")
    cfg, n = rewrite_file(args.config, args.url, args.out)
    if n == 0:
        raise SystemExit(f"{args.config}: no agent with an api_base")
    print(cfg.get("job_name", ""))


if __name__ == "__main__":
    main()
