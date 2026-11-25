"""A2: baselines for the A1 ranking agreement.

Question: is the agreement A1 finds (tau between a synthetic set and TB2) good? It is placed between
a floor and a ceiling, with a cheap benchmark in the middle. Everything uses A1's models, tasks,
scores and Kendall's tau-b (analysis/a1_rank_agreement.py), so the numbers are directly comparable.

  floor    tau between TB2's ranking and a random ordering of the models. All 6! = 720 orderings are
           enumerated, so there is no sampling: tau is the mean (0 by symmetry), the interval holds
           the middle 95% of orderings.
  proxy    E8 (LiveCodeBench v6, single-turn coding, scripts/e8_lcb.py) against TB2, computed like
           A1: 95% bootstrap CI over tasks, each set resampled independently.
  sets     Nemotron and TerminalWorld against TB2, as in A1.
  ceiling  TB2 against itself: the TB2 tasks are split at random into two halves, and tau between
           the halves' rankings is recorded. tau is the median over splits, the interval the middle
           95%. Each half has half the tasks, so it is noisier than the full set and the ceiling is a
           conservative (low) estimate.

  p_perm   share of the 720 orderings whose tau with TB2 is at least the row's tau (one-sided): how
           often a random ranking agrees with TB2 this well. Blank for the floor and the ceiling.

Same data, exclusions and trial cap as A1 (see its docstring), plus results/e8_lcb.csv.

Usage:
  F="results/e4_deepseek-v3.2.csv results/e4_gpt-oss-120b.csv results/e4_gpt-oss-20b.csv \\
     results/e4_qwen3.5-9b.csv results/e5_tb2.csv results/e5_tb2.rerun2.csv \\
     results/e6_qwen3-8b.csv results/e6_qwen3-8b.rerun2.csv \\
     results/e6_nemotron-terminal-8b.csv results/e6_nemotron-terminal-8b.rerun2.csv \\
     results/tb2_public.csv results/e8_lcb.csv"
  EX="--exclude tasks/exclude_analysis.txt --exclude tasks/tb2_unstable.txt"
  uv run python analysis/a2_baselines.py $F $EX --max-trials 3 --out results/a2_baselines.csv
(in zsh, write ${=F} and ${=EX})
"""
import argparse
import itertools
import random
import statistics
from pathlib import Path

from a1_rank_agreement import SETS as A1_SETS
from a1_rank_agreement import analyse, ci, common_models, common_tasks, kendall_tau_b, scores, write_csv
from load_results import dedupe, exclusions, load_rows, task_pass_rates

REF = "tb2"
PROXY = "e8"
SETS = (*A1_SETS, PROXY)
COLUMNS = ["baseline", "pair", "n_models", "n_tasks", "tau", "tau_lo", "tau_hi", "p_perm"]


def permutation_taus(ref):
    """tau-b between `ref` ({model: score}) and every ordering of its models, sorted."""
    models = sorted(ref)
    return sorted(kendall_tau_b(dict(zip(models, order)), ref)
                  for order in itertools.permutations(range(len(models))))


def p_perm(tau, perm):
    """Share of orderings whose tau is at least `tau` (small tolerance for float ties)."""
    return sum(t >= tau - 1e-9 for t in perm) / len(perm)


def split_half_taus(rates, models, task_set, tasks, n_split=10000, seed=13):
    """tau between the rankings of two random halves of `tasks`, one value per split."""
    rng = random.Random(seed)
    half = len(tasks) // 2
    out = []
    for _ in range(n_split):
        order = list(tasks)
        rng.shuffle(order)
        tau = kendall_tau_b(scores(rates, models, task_set, order[:half]),
                            scores(rates, models, task_set, order[half:2 * half]))
        if tau == tau:  # nan when one half ties every model
            out.append(tau)
    return out


def baselines(rates, n_boot=10000, n_split=10000, seed=13):
    models = common_models(rates, SETS)
    if len(models) < 3:
        raise SystemExit(f"need at least 3 models with results on {SETS}, found {models}")
    tasks = {s: common_tasks(rates, models, s) for s in SETS}
    perm = permutation_taus(scores(rates, models, REF, tasks[REF]))
    # A1's sets exactly as A1 runs them (same bootstrap draws, so the same CIs), and E8 on its own.
    agree = {r["pair"]: r for r in analyse(rates, "main", A1_SETS, n_boot, seed)[0]}
    agree |= {r["pair"]: r for r in analyse(rates, "main", (PROXY, REF), n_boot, seed)[0]}

    lo, hi = ci(perm)
    rows = [{"baseline": "floor", "pair": f"random-{REF}", "n_models": len(models), "n_tasks": "",
             "tau": statistics.mean(perm), "tau_lo": lo, "tau_hi": hi, "p_perm": ""}]
    for name, s in (("proxy", PROXY), ("set", "nemotron"), ("set", "terminalworld")):
        r = agree[f"{s}-{REF}"]
        rows.append({"baseline": name, "pair": r["pair"], "n_models": r["n_models"], "n_tasks": r["n_tasks"],
                     "tau": r["tau"], "tau_lo": r["tau_lo"], "tau_hi": r["tau_hi"],
                     "p_perm": p_perm(r["tau"], perm)})
    half = split_half_taus(rates, models, REF, tasks[REF], n_split, seed)
    lo, hi = ci(half)
    n = len(tasks[REF]) // 2
    rows.append({"baseline": "ceiling", "pair": f"{REF}half-{REF}half", "n_models": len(models),
                 "n_tasks": f"{n}/{n}", "tau": statistics.median(half), "tau_lo": lo, "tau_hi": hi,
                 "p_perm": ""})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude", action="append", type=Path, default=[],
                    help="task list to drop (repeatable), e.g. tasks/exclude_analysis.txt")
    ap.add_argument("--max-trials", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--n-split", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)
    rows = dedupe(load_rows(args.results))
    rates = task_pass_rates(rows, exclusions(args.exclude), args.max_trials)
    out = baselines(rates, args.n_boot, args.n_split, args.seed)
    write_csv(args.out, COLUMNS, out)
    for r in out:
        p = f"  p={r['p_perm']:.3f}" if r["p_perm"] != "" else ""
        print(f"{r['baseline']:8} {r['pair']:20} n={str(r['n_tasks']):8} "
              f"tau={r['tau']:.3f} [{r['tau_lo']:.3f}, {r['tau_hi']:.3f}]{p}")
    return out


if __name__ == "__main__":
    main()
