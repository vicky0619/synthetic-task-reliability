"""Estimate total run budget from pilot result CSVs."""
import argparse
import csv
from pathlib import Path

import yaml

NOTE = ("Note: n_input_tokens includes cached tokens, so llm_usd is a slight overestimate "
        "for providers with cache discounts. Costs use listed prices, not reported cost.")


def planned_trials(run_cfg, task_set):
    for key in ("planned_tasks", "trials"):
        if task_set not in run_cfg[key]:
            raise ValueError(f"task_set {task_set!r} is missing from {key} in run config")
    return run_cfg["planned_tasks"][task_set] * run_cfg["trials"][task_set]


def _mean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def _estimate_one(model, cfg, task_set, rows, run_cfg):
    own = [r for r in rows if r["model"] == model and r["task_set"] == task_set]
    proxy = cfg.get("proxy")
    src = own or [r for r in rows if proxy and r["model"] == proxy and r["task_set"] == task_set]
    n = planned_trials(run_cfg, task_set)
    mean_in, mean_out = _mean(src, "tokens_in"), _mean(src, "tokens_out")
    mean_wall = _mean(src, "wall_time")
    passes = [r["pass"] for r in own if r.get("pass") is not None]
    if cfg.get("agent") in ("nop", "oracle"):
        llm = 0
    elif mean_in is None or mean_out is None:
        llm = None
    else:
        for key in ("usd_per_mtok_in", "usd_per_mtok_out"):
            if key not in cfg:
                raise ValueError(f"model {model!r} is missing {key} in models config")
        llm = n * (mean_in * cfg["usd_per_mtok_in"] + mean_out * cfg["usd_per_mtok_out"]) / 1e6
    sandbox = None if mean_wall is None else n * mean_wall / 3600 * run_cfg["sandbox_usd_per_hour"]
    return {"model": model, "task_set": task_set, "n_pilot": len(own),
            "pass_rate": sum(passes) / len(passes) if passes else None,
            "mean_tokens_in": mean_in, "mean_tokens_out": mean_out,
            "planned_trials": n, "llm_usd": llm, "sandbox_usd": sandbox}


def _public_sets(model, cfg, run_cfg):
    """Task sets with no own runs: taken from public data, or outside `task_sets`."""
    planned = run_cfg["planned_tasks"]
    for key in ("public_sets", "task_sets"):
        for ts in cfg.get(key, []):
            if ts not in planned:
                raise ValueError(f"model {model!r} lists unknown task set {ts!r} in {key}")
    own = cfg.get("task_sets", list(planned))
    return [ts for ts in planned if ts in cfg.get("public_sets", []) or ts not in own]


def estimate(rows, run_cfg, models):
    out = []
    for model, cfg in models.items():
        proxy = cfg.get("proxy")
        sets = sorted({r["task_set"] for r in rows if r["model"] in (model, proxy)})
        public = _public_sets(model, cfg, run_cfg)
        if not sets:
            out.append({"model": model, "task_set": None, "n_pilot": 0, "pass_rate": None,
                        "mean_tokens_in": None, "mean_tokens_out": None, "planned_trials": None,
                        "llm_usd": None, "sandbox_usd": None})
        for ts in sets:
            if ts in public:
                continue
            out.append(_estimate_one(model, cfg, ts, rows, run_cfg))
    return out


def count_missing_pairs(results, run_cfg, models):
    """Number of expected (model, task_set) pairs without a complete cost estimate."""
    done = {(r["model"], r["task_set"]) for r in results
            if r["llm_usd"] is not None and r["sandbox_usd"] is not None}
    return sum((m, ts) not in done for m, cfg in models.items() for ts in run_cfg["planned_tasks"]
               if ts not in _public_sets(m, cfg, run_cfg))


def _num(v):
    return None if v == "" else float(v)


def _load_rows(paths):
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                rows.append({"model": r["model"], "task_set": r["task_set"], "task_id": r["task_id"],
                             "trial": r["trial"], "pass": _num(r["pass"]),
                             "tokens_in": _num(r["tokens_in"]), "tokens_out": _num(r["tokens_out"]),
                             "wall_time": _num(r["wall_time"]), "cost": _num(r["cost"])})
    return rows


def _fmt(v, spec):
    return "no data" if v is None else format(v, spec)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+", type=Path)
    ap.add_argument("--run", type=Path, default=Path("configs/run.yaml"))
    ap.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    args = ap.parse_args(argv)
    run_cfg = yaml.safe_load(args.run.read_text())
    models = yaml.safe_load(args.models.read_text())
    results = estimate(_load_rows(args.csvs), run_cfg, models)

    print(f"{'model':<24}{'task_set':<15}{'n_pilot':>8}{'pass':>9}{'tok_in':>12}{'tok_out':>12}"
          f"{'trials':>8}{'llm_usd':>10}{'sandbox_usd':>13}")
    for r in results:
        print(f"{r['model']:<24}{r['task_set'] or '-':<15}{r['n_pilot']:>8}"
              f"{_fmt(r['pass_rate'], '.2f'):>9}{_fmt(r['mean_tokens_in'], '.0f'):>12}"
              f"{_fmt(r['mean_tokens_out'], '.0f'):>12}{_fmt(r['planned_trials'], 'd'):>8}"
              f"{_fmt(r['llm_usd'], '.2f'):>10}{_fmt(r['sandbox_usd'], '.2f'):>13}")
    llm = sum(r["llm_usd"] or 0 for r in results)
    sandbox = sum(r["sandbox_usd"] or 0 for r in results)
    credit = run_cfg["credit_usd"]
    print(f"\nTotal inference: ${llm:.2f} of ${credit['inference']} credit")
    print(f"Total sandbox:   ${sandbox:.2f} of ${credit['sandbox']} credit")
    missing = count_missing_pairs(results, run_cfg, models)
    if missing:
        print(f"WARNING: {missing} model/set pairs have no estimate; total is a lower bound.")
    print(NOTE)


if __name__ == "__main__":
    main()
