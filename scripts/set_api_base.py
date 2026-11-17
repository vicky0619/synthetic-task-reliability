"""Point the LLM agent of a Harbor job config at another api_base (used by run_with_vllm.sbatch).

Works on a generated job YAML (configs/jobs/*.yaml) or on the config.json Harbor saves in a job
directory (so a resumed job reaches a vLLM server that came back on a new node or port). Only
agents that already have an api_base (Babel-served models) are changed.

  python scripts/set_api_base.py configs/jobs/nemotron__qwen3-8b__full.yaml http://localhost:8123/v1 \
      --out logs/nemotron__qwen3-8b__full.yaml      # prints the job name
  python scripts/set_api_base.py jobs/nemotron__qwen3-8b__full/config.json http://localhost:8123/v1
"""
import argparse
import json
from pathlib import Path

import yaml


def set_api_base(cfg, url):
    """Return the number of agents changed."""
    n = 0
    for agent in cfg.get("agents") or []:
        kwargs = agent.get("kwargs") or {}
        if "api_base" in kwargs:
            kwargs["api_base"] = url
            n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("url")
    ap.add_argument("--out", type=Path, help="write here instead of in place")
    args = ap.parse_args(argv)
    is_json = args.config.suffix == ".json"
    text = args.config.read_text()
    cfg = json.loads(text) if is_json else yaml.safe_load(text)
    if set_api_base(cfg, args.url) == 0:
        raise SystemExit(f"{args.config}: no agent with an api_base")
    out = args.out or args.config
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2) if is_json else yaml.safe_dump(cfg, sort_keys=False))
    print(cfg.get("job_name", ""))


if __name__ == "__main__":
    main()
