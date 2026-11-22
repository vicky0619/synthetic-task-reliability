"""A1: ranking agreement between task sets.

Question: do the synthetic task sets rank the models in the same order as TB2?

Models: those with results on every task set compared (6 for Nemotron, TerminalWorld and TB2).
Tasks: per set, the tasks every one of those models has a result for, so all models are scored on
the same tasks.
  score(m, s)   task-mean pass rate of model m on set s (each task = mean over its trials)
  tau           Kendall's tau-b between the scores of two sets: (agreeing - disagreeing model pairs),
                adjusted for ties. 6 models give 15 pairs, so one swapped pair costs 2/15 = 0.13.
  rho           Spearman's rho: correlation of the two sets' ranks (ties share the average rank)
  swapped       model pairs ordered oppositely by the two sets, with the score gap in each

CIs: bootstrap over tasks. Each replicate resamples tasks within every set independently (the same
resampled tasks for all models of a set) and recomputes the scores, tau and rho. 95% percentile
intervals.

Conventions (docs/e5-e6-runs.md, Step 5; docs/p2-handover.md, "For the analysis"): list first-pass
CSVs before their reruns; always drop tasks/exclude_analysis.txt; drop tasks/tb2_unstable.txt
because the TB2 column mixes public runs with ours; --max-trials 3 because public TB2 has about 5
trials per task and our runs 3. Check: without qwen3.5-9b (its synthetic-set runs used Sail
sandboxes, everything else Modal).

Usage:
  F="results/e4_deepseek-v3.2.csv results/e4_gpt-oss-120b.csv results/e4_gpt-oss-20b.csv \\
     results/e4_qwen3.5-9b.csv results/e5_tb2.csv results/e5_tb2.rerun2.csv \\
     results/e6_qwen3-8b.csv results/e6_qwen3-8b.rerun2.csv \\
     results/e6_nemotron-terminal-8b.csv results/e6_nemotron-terminal-8b.rerun2.csv results/tb2_public.csv"
  EX="--exclude tasks/exclude_analysis.txt --exclude tasks/tb2_unstable.txt"
  uv run python analysis/a1_rank_agreement.py $F $EX --max-trials 3 --label main \\
      --out results/a1_rank_agreement.csv --scores results/a1_model_scores.csv
  uv run python analysis/a1_rank_agreement.py $F $EX --max-trials 3 --drop-model qwen3.5-9b \\
      --label no_qwen3.5 --out results/a1_rank_agreement_no_qwen3.5.csv
"""
import argparse
import csv
import itertools
import math
import random
from pathlib import Path

from load_results import dedupe, exclusions, load_rows, mean, task_pass_rates

SETS = ("nemotron", "terminalworld", "tb2")
COLUMNS = ["pair", "subset", "n_models", "n_tasks", "tau", "tau_lo", "tau_hi", "rho", "rho_lo",
           "rho_hi", "swapped"]
SCORE_COLUMNS = ["task_set", "subset", "model", "n_tasks", "score", "score_lo", "score_hi", "rank"]


def _sign(x):
    return (x > 0) - (x < 0)


def kendall_tau_b(a, b):
    """Kendall's tau-b between two {model: score} dicts with the same models."""
    conc = disc = ties_a = ties_b = 0
    for x, y in itertools.combinations(sorted(a), 2):
        sa, sb = _sign(a[x] - a[y]), _sign(b[x] - b[y])
        if sa == 0 and sb == 0:
            continue
        if sa == 0:
            ties_a += 1
        elif sb == 0:
            ties_b += 1
        elif sa == sb:
            conc += 1
        else:
            disc += 1
    denom = math.sqrt((conc + disc + ties_a) * (conc + disc + ties_b))
    return (conc - disc) / denom if denom else float("nan")


def ranks(scores):
    """{model: rank}, 1 = highest score; tied models share the average rank."""
    order = sorted(scores, key=lambda m: -scores[m])
    out, i = {}, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for m in order[i:j + 1]:
            out[m] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman_rho(a, b):
    ra, rb = ranks(a), ranks(b)
    ms = sorted(a)
    ma, mb = mean(ra[m] for m in ms), mean(rb[m] for m in ms)
    sxy = sum((ra[m] - ma) * (rb[m] - mb) for m in ms)
    sxx = sum((ra[m] - ma) ** 2 for m in ms)
    syy = sum((rb[m] - mb) ** 2 for m in ms)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else float("nan")


def swapped(a, b):
    """'x>y (+0.023 / -0.004)' for each model pair the two sets order oppositely."""
    out = []
    for x, y in itertools.combinations(sorted(a, key=lambda m: -a[m]), 2):
        if _sign(a[x] - a[y]) * _sign(b[x] - b[y]) < 0:
            out.append(f"{x}>{y} ({a[x] - a[y]:+.3f} / {b[x] - b[y]:+.3f})")
    return "; ".join(out)


def common_models(rates, sets):
    """Models with results on every set in `sets`."""
    per_set = [{m for (m, ts) in rates if ts == s} for s in sets]
    return sorted(set.intersection(*per_set)) if per_set else []


def common_tasks(rates, models, task_set):
    """Tasks of `task_set` that every model in `models` has a result for."""
    return sorted(set.intersection(*(set(rates[(m, task_set)]) for m in models)))


def scores(rates, models, task_set, tasks):
    return {m: mean(rates[(m, task_set)][t] for t in tasks) for m in models}


def ci(values, level=0.95):
    vals = sorted(v for v in values if not math.isnan(v))
    if not vals:
        return float("nan"), float("nan")
    lo_i = int(math.floor((1 - level) / 2 * (len(vals) - 1)))
    hi_i = int(math.ceil((1 + level) / 2 * (len(vals) - 1)))
    return vals[lo_i], vals[hi_i]


def analyse(rates, subset="main", sets=SETS, n_boot=10000, seed=13):
    """(pair rows, score rows)."""
    models = common_models(rates, sets)
    if len(models) < 3:
        raise SystemExit(f"need at least 3 models with results on all of {list(sets)}, got {models}")
    tasks = {s: common_tasks(rates, models, s) for s in sets}
    point = {s: scores(rates, models, s, tasks[s]) for s in sets}

    rng = random.Random(seed)
    reps = []
    for _ in range(n_boot):
        reps.append({s: scores(rates, models, s, [tasks[s][rng.randrange(len(tasks[s]))] for _ in tasks[s]])
                     for s in sets})

    out = []
    for a, b in itertools.combinations(sets, 2):
        tau_lo, tau_hi = ci(kendall_tau_b(r[a], r[b]) for r in reps)
        rho_lo, rho_hi = ci(spearman_rho(r[a], r[b]) for r in reps)
        out.append({"pair": f"{a}-{b}", "subset": subset, "n_models": len(models),
                    "n_tasks": f"{len(tasks[a])}/{len(tasks[b])}",
                    "tau": kendall_tau_b(point[a], point[b]), "tau_lo": tau_lo, "tau_hi": tau_hi,
                    "rho": spearman_rho(point[a], point[b]), "rho_lo": rho_lo, "rho_hi": rho_hi,
                    "swapped": swapped(point[a], point[b])})

    score_rows = []
    for s in sets:
        rk = ranks(point[s])
        for m in sorted(models, key=lambda m: rk[m]):
            lo, hi = ci(r[s][m] for r in reps)
            score_rows.append({"task_set": s, "subset": subset, "model": m, "n_tasks": len(tasks[s]),
                               "score": point[s][m], "score_lo": lo, "score_hi": hi, "rank": rk[m]})
    return out, score_rows


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else v


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k, "")) for k in columns})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", nargs="+", type=Path, help="collector CSVs, first passes before reruns")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--scores", type=Path, help="also write each model's score and rank per set")
    ap.add_argument("--exclude", action="append", type=Path, default=[],
                    help="task-list file of <set>/<task> lines to drop (repeatable)")
    ap.add_argument("--max-trials", type=int, help="use trials 1..n per task only")
    ap.add_argument("--drop-model", action="append", default=[], help="leave a model out (repeatable)")
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--label", default="main", help="value of the `subset` column")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)
    rows = [r for r in dedupe(load_rows(args.results)) if r["model"] not in args.drop_model]
    rates = task_pass_rates(rows, exclusions(args.exclude), args.max_trials)
    out, score_rows = analyse(rates, args.label, args.sets, args.n_boot, args.seed)
    write_csv(args.out, COLUMNS, out)
    if args.scores:
        write_csv(args.scores, SCORE_COLUMNS, score_rows)
    for r in score_rows:
        print(f"{r['task_set']:<14} {r['rank']:>4.1f}  {r['model']:<22} {r['score']:.3f} "
              f"[{r['score_lo']:.3f}, {r['score_hi']:.3f}]")
    for r in out:
        print(f"{r['pair']:<28} n={r['n_tasks']:<8} tau={r['tau']:.3f} [{r['tau_lo']:.3f}, {r['tau_hi']:.3f}]"
              f"  rho={r['rho']:.3f}  {r['swapped']}")
    return out


if __name__ == "__main__":
    main()
