"""A5: generator self-preference.

Question: does DeepSeek-V3.2, the teacher model that generated the Nemotron synthetic tasks
(Pi et al. 2026, arXiv 2602.21193), do better on Nemotron, relative to the other models,
than on TB2?

On each task set, only tasks that every included model has results for are used, so all models are
scored on the same tasks. For model m on set d:
  p_m(d)    task-mean pass rate
  rank_m(d) rank among models (1 = best; ties share the average rank)
  z_m(d)    (p_m(d) - mean over models) / sd over models
  rlo_m(d)  logit(p_m(d)) - mean over models of logit(p(d))   (relative log-odds, rates clipped)
Shift for each comparison set c vs the reference set (TB2 by default):
  z_shift_m   = z_m(c) - z_m(ref)
  rlo_shift_m = rlo_m(c) - rlo_m(ref)
Self-preference shows up as a positive shift for the generator that is larger than every other model's
shift. Z-scores sum to zero over models, so the other models act as the null: we report the
generator's shift rank among all models and a bootstrap CI (tasks resampled within each set).

Usage:
  python analysis/a5_self_preference.py results/e4_*.csv results/e5_tb2.csv results/e6_*.csv \
      results/tb2_public.csv --out results/a5_self_preference.csv \
      --exclude tasks/exclude_analysis.txt --exclude tasks/tb2_unstable.txt
The TB2 side mixes public runs (2025-11 to 2026-02) with our Modal runs (E5), so drop the 11 TB2 tasks
that broke since (tasks/tb2_unstable.txt; P3's Recommendation 3). Nemotron-Terminal-8B is left out by default
(see STUDENTS).
"""
import argparse
import csv
import math
import random
import statistics
from pathlib import Path

from a4_inflation import ci
from load_results import dedupe, exclusions, load_rows, task_pass_rates

GENERATOR = "deepseek-v3.2"
NON_LLM = {"nop", "oracle"}
# Fine-tuned on trajectories DeepSeek-V3.2 generated for Nemotron-style tasks, so its Nemotron advantage is the
# A4 effect, not a fair member of the null set. Excluded unless listed in --models.
STUDENTS = {"nemotron-terminal-8b"}
COLUMNS = ["model", "set", "n_tasks", "pass_rate", "rank", "z", "rlo",
           "z_shift", "z_shift_lo", "z_shift_hi", "rlo_shift", "rlo_shift_lo", "rlo_shift_hi",
           "shift_rank"]


def common_tasks(rates, models, task_set):
    keys = [set(rates.get((m, task_set), {})) for m in models]
    return sorted(set.intersection(*keys)) if keys and all(keys) else []


def _logit(p, n):
    eps = 0.5 / max(n, 1)
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


def _ranks(values):
    """Average ranks, 1 = highest value."""
    order = sorted(values, key=lambda kv: -kv[1])
    ranks, i = {}, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and order[j + 1][1] == order[i][1]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k][0]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def set_scores(rate_table, models, tasks):
    """{model: (p, rank, z, rlo)} on one set given {model: {task: rate}} and the task list."""
    n = len(tasks)
    p = {m: sum(rate_table[m][t] for t in tasks) / n for m in models}
    mu = statistics.fmean(p.values())
    sd = statistics.pstdev(p.values())
    lg = {m: _logit(p[m], n) for m in models}
    lmu = statistics.fmean(lg.values())
    ranks = _ranks(list(p.items()))
    return {m: (p[m], ranks[m], (p[m] - mu) / sd if sd > 0 else 0.0, lg[m] - lmu) for m in models}


def analyse(rates, models, sets, ref="tb2", n_boot=5000, seed=13):
    tasks = {s: common_tasks(rates, models, s) for s in sets}
    missing = [s for s in sets if not tasks[s]]
    if missing:
        raise SystemExit(f"no task shared by all models on: {missing}. Drop a model with --models.")
    tables = {s: {m: rates[(m, s)] for m in models} for s in sets}
    point = {s: set_scores(tables[s], models, tasks[s]) for s in sets}

    rng = random.Random(seed)
    reps = []
    for _ in range(n_boot):
        rep = {}
        for s in sets:
            sample = [tasks[s][rng.randrange(len(tasks[s]))] for _ in tasks[s]]
            rep[s] = set_scores(tables[s], models, sample)
        reps.append(rep)

    rows = []
    for s in sets:
        for m in models:
            pm, rk, z, rlo = point[s][m]
            row = {"model": m, "set": s, "n_tasks": len(tasks[s]), "pass_rate": pm, "rank": rk,
                   "z": z, "rlo": rlo}
            if s != ref:
                row["z_shift"] = z - point[ref][m][2]
                row["rlo_shift"] = rlo - point[ref][m][3]
                row["z_shift_lo"], row["z_shift_hi"] = ci(r[s][m][2] - r[ref][m][2] for r in reps)
                row["rlo_shift_lo"], row["rlo_shift_hi"] = ci(r[s][m][3] - r[ref][m][3] for r in reps)
            rows.append(row)
    for s in sets:
        if s == ref:
            continue
        shifts = [(r["model"], r["z_shift"]) for r in rows if r["set"] == s]
        sr = _ranks(shifts)
        for r in rows:
            if r["set"] == s:
                r["shift_rank"] = sr[r["model"]]
    return rows


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else v


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--generator", default=GENERATOR)
    ap.add_argument("--models", help="comma-separated aliases (default: every model with all sets)")
    ap.add_argument("--sets", default="nemotron,terminalworld,tb2")
    ap.add_argument("--ref", default="tb2")
    ap.add_argument("--exclude", action="append", type=Path, default=[],
                    help="task-list file of <set>/<task> lines to drop (repeatable), e.g. "
                         "tasks/exclude_analysis.txt, tasks/tb2_unstable.txt")
    ap.add_argument("--exclude-flags", type=Path)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-trials", type=int, help="use trials 1..n per task only")
    args = ap.parse_args(argv)
    sets = args.sets.split(",")
    rows = dedupe(load_rows(args.results))
    exclude = exclusions(args.exclude, args.exclude_flags)
    rates = task_pass_rates(rows, exclude, args.max_trials)
    if args.models:
        models = args.models.split(",")
    else:
        models = sorted({m for m, _ in rates
                         if m not in NON_LLM | STUDENTS and all((m, s) in rates for s in sets)})
    if args.generator not in models:
        raise SystemExit(f"generator {args.generator!r} lacks results on one of {sets}; have {models}")
    if len(models) < 3:
        raise SystemExit(f"need at least 3 models with results on {sets}, have {models}")
    out = analyse(rates, models, sets, args.ref, args.n_boot, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in out:
            w.writerow({k: _fmt(r.get(k, "")) for k in COLUMNS})
    for r in out:
        if r["set"] != args.ref:
            mark = " <- generator" if r["model"] == args.generator else ""
            print(f"{r['set']:<14} {r['model']:<20} rank {r['rank']:.1f}  z_shift {r['z_shift']:+.2f} "
                  f"[{r['z_shift_lo']:+.2f}, {r['z_shift_hi']:+.2f}]  shift_rank {r['shift_rank']:.1f}{mark}")
    return out


if __name__ == "__main__":
    main()
