"""A4: synthetic-training inflation.

Question: does Nemotron-Terminal-8B (Qwen3-8B fine-tuned on Nemotron synthetic data) gain more over
Qwen3-8B on Nemotron tasks than on TerminalWorld and TB2?

For each task set d, on the tasks both models have results for:
  p_base(d), p_tuned(d)  task-mean pass rates (each task = mean over its trials)
  gain(d)       = p_tuned - p_base
  norm_gain(d)  = gain / (1 - p_base)          (share of the base model's headroom closed)
  log_or(d)     = logit(p_tuned) - logit(p_base) (pass rates clipped to [0.5/n, 1 - 0.5/n])
Contrasts (difference in differences): gain(a) - gain(b) for (nemotron, tb2), (nemotron,
terminalworld), (terminalworld, tb2), and the same for norm_gain.

CIs: paired bootstrap over tasks. Each replicate resamples tasks within every set independently and
uses the same resampled tasks for both models, so per-task difficulty cancels.

Also per task set: discordant tasks (majority vote over trials): only tuned passes vs only base passes,
with an exact two-sided McNemar p-value. Breakdown by Nemotron difficulty and category is written
with --by-stratum.

Usage:
  python analysis/a4_inflation.py results/e5_*.csv results/e6_*.csv \
      --out results/a4_inflation.csv --exclude tasks/exclude_analysis.txt [--exclude tasks/tb2_unstable.txt] \
      [--by-stratum] [--label main]
"""
import argparse
import csv
import math
import random
import re
from math import comb
from pathlib import Path

from load_results import dedupe, exclusions, load_rows, mean, task_pass_rates

BASE, TUNED = "qwen3-8b", "nemotron-terminal-8b"
SETS = ("nemotron", "terminalworld", "tb2")
CONTRASTS = (("nemotron", "tb2"), ("nemotron", "terminalworld"), ("terminalworld", "tb2"))
COLUMNS = ["row", "subset", "n_tasks", "p_base", "p_tuned", "gain", "gain_lo", "gain_hi",
           "norm_gain", "norm_gain_lo", "norm_gain_hi", "log_or", "only_tuned", "only_base", "mcnemar_p"]


def paired_tasks(rates, task_set, base=BASE, tuned=TUNED):
    """[(base_rate, tuned_rate)] for tasks in `task_set` that both models have."""
    b, t = rates.get((base, task_set), {}), rates.get((tuned, task_set), {})
    return [(b[k], t[k]) for k in sorted(b.keys() & t.keys())]


def stats(pairs):
    pb, pt = mean(p[0] for p in pairs), mean(p[1] for p in pairs)
    gain = pt - pb
    norm = gain / (1 - pb) if pb < 1 else float("nan")
    return pb, pt, gain, norm


def log_odds_ratio(pb, pt, n):
    eps = 0.5 / max(n, 1)
    clip = lambda p: min(max(p, eps), 1 - eps)
    lg = lambda p: math.log(clip(p) / (1 - clip(p)))
    return lg(pt) - lg(pb)


def mcnemar(pairs):
    """Discordant counts on majority vote (pass rate > 0.5) and the exact two-sided p-value."""
    only_t = sum(1 for b, t in pairs if t > 0.5 >= b)
    only_b = sum(1 for b, t in pairs if b > 0.5 >= t)
    n = only_t + only_b
    if n == 0:
        return only_t, only_b, 1.0
    k = min(only_t, only_b)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return only_t, only_b, min(p, 1.0)


def bootstrap(pairs_by_set, n_boot=10000, seed=13):
    """Replicates of {set: (gain, norm_gain)}; tasks resampled within each set."""
    rng = random.Random(seed)
    reps = []
    for _ in range(n_boot):
        rep = {}
        for s, pairs in pairs_by_set.items():
            if not pairs:
                continue
            sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
            _, _, g, ng = stats(sample)
            rep[s] = (g, ng)
        reps.append(rep)
    return reps


def ci(values, level=0.95):
    vals = sorted(v for v in values if not math.isnan(v))
    if not vals:
        return float("nan"), float("nan")
    lo_i = int(math.floor((1 - level) / 2 * (len(vals) - 1)))
    hi_i = int(math.ceil((1 + level) / 2 * (len(vals) - 1)))
    return vals[lo_i], vals[hi_i]


def analyse(rates, subset="all", n_boot=10000, seed=13, sets=SETS):
    pairs_by_set = {s: paired_tasks(rates, s) for s in sets}
    reps = bootstrap(pairs_by_set, n_boot, seed)
    out = []
    for s, pairs in pairs_by_set.items():
        if not pairs:
            continue
        pb, pt, g, ng = stats(pairs)
        g_lo, g_hi = ci(r[s][0] for r in reps)
        n_lo, n_hi = ci(r[s][1] for r in reps)
        ot, ob, p = mcnemar(pairs)
        out.append({"row": s, "subset": subset, "n_tasks": len(pairs), "p_base": pb, "p_tuned": pt,
                    "gain": g, "gain_lo": g_lo, "gain_hi": g_hi, "norm_gain": ng,
                    "norm_gain_lo": n_lo, "norm_gain_hi": n_hi,
                    "log_or": log_odds_ratio(pb, pt, len(pairs)),
                    "only_tuned": ot, "only_base": ob, "mcnemar_p": p})
    point = {r["row"]: r for r in out}
    for a, b in CONTRASTS:
        if a not in point or b not in point:
            continue
        g_lo, g_hi = ci(r[a][0] - r[b][0] for r in reps)
        n_lo, n_hi = ci(r[a][1] - r[b][1] for r in reps)
        out.append({"row": f"{a}-{b}", "subset": subset,
                    "n_tasks": f"{point[a]['n_tasks']}/{point[b]['n_tasks']}",
                    "gain": point[a]["gain"] - point[b]["gain"], "gain_lo": g_lo, "gain_hi": g_hi,
                    "norm_gain": point[a]["norm_gain"] - point[b]["norm_gain"],
                    "norm_gain_lo": n_lo, "norm_gain_hi": n_hi})
    return out


def nemotron_stratum(task_id):
    """('easy', 'data_processing') from 'easy__data_processing_task_0029'."""
    tier, rest = task_id.split("__", 1)
    return tier, re.sub(r"_task_\d+$", "", rest)


def by_stratum(rates, n_boot=2000, seed=13):
    """Nemotron gain per difficulty and per category (no contrasts)."""
    out = []
    groups = {}
    for (model, ts), tasks in rates.items():
        if ts != "nemotron":
            continue
        for t, v in tasks.items():
            tier, cat = nemotron_stratum(t)
            for g in (f"difficulty={tier}", f"category={cat}"):
                groups.setdefault(g, {}).setdefault((model, ts), {})[t] = v
    for g in sorted(groups):
        out += analyse(groups[g], subset=g, n_boot=n_boot, seed=seed, sets=("nemotron",))
    return out


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else v


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", type=Path, help="collector CSVs or directories")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--exclude", action="append", type=Path, default=[],
                    help="task-list file of <set>/<task> lines to drop (repeatable), e.g. "
                         "tasks/exclude_analysis.txt, tasks/tb2_unstable.txt")
    ap.add_argument("--exclude-flags", type=Path, help="E7 flags CSV; flagged tasks are dropped")
    ap.add_argument("--by-stratum", action="store_true")
    ap.add_argument("--label", help="value of the `subset` column for the main rows (default all/filtered)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-trials", type=int, help="use trials 1..n per task only")
    args = ap.parse_args(argv)
    rows = dedupe(load_rows(args.results))
    exclude = exclusions(args.exclude, args.exclude_flags)
    rates = task_pass_rates(rows, exclude, args.max_trials)
    out = analyse(rates, args.label or ("filtered" if exclude else "all"), args.n_boot, args.seed)
    if args.by_stratum:
        out += by_stratum(rates, min(args.n_boot, 2000), args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in out:
            w.writerow({k: _fmt(r.get(k, "")) for k in COLUMNS})
    for r in out:
        if not r["subset"].startswith(("difficulty=", "category=")):
            print(f"{r['row']:<26} n={r['n_tasks']!s:<8} gain={r['gain']:+.3f} "
                  f"[{r['gain_lo']:+.3f}, {r['gain_hi']:+.3f}]  norm={r['norm_gain']:+.3f}")
    return out


if __name__ == "__main__":
    main()
