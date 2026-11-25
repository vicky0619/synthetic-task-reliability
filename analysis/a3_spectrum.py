"""A3: agreement along the spectrum and on Nemotron subsets.

Questions:
  1. Spectrum: does agreement with TB2 grow with human grounding (Nemotron < TerminalWorld < the TB2
     ceiling)? A1 and A2 compare sets of different sizes (258, 91, 39 tasks), and fewer tasks give
     noisier rankings, so here every set is cut to the same size.
  2. Subsets: do some Nemotron categories or difficulty levels rank the models more like TB2? Only
     skill-based Nemotron tasks were run (adapted ones have no environments, docs/p2-plan.md), so
     the subsets are the 8 categories and 2 difficulty levels in the task ids
     (<difficulty>__<category>_task_<n>).

Models, tasks, scores and Kendall's tau-b are A1's (analysis/a1_rank_agreement.py).

Spectrum (--out). Each of --n-rep rounds splits TB2's tasks at random into halves A and B, and draws
as many tasks as a half holds, without replacement, from Nemotron and from TerminalWorld. Against
half B it records tau for Nemotron, TerminalWorld and half A (the ceiling). Every comparison is then
k tasks against k tasks, and the three share half B within a round, so their differences are paired.
  rows: one per set (tau = median over rounds, interval = middle 95%), and one per difference
  (median and middle 95% of the per-round difference; share_gt0 = share of rounds above 0).

Subsets (--subsets). Each Nemotron difficulty level and category against the full TB2 set.
  tau, tau_lo/hi   tau on all of the subset's tasks; 95% bootstrap CI over its tasks, as in A1
  rand_*           median and middle 95% of tau for random sets of the same size drawn from all of
                   Nemotron (--n-rep draws): what a subset of that size gives by chance
  p_low            share of those random sets with tau at or below the subset's (one-sided): small
                   means the subset ranks the models less like TB2 than Nemotron as a whole does.
                   With 10 subsets, about one p_low below 0.1 is expected by chance.

Usage (same F and EX as A1, see its docstring):
  uv run python analysis/a3_spectrum.py $F $EX --max-trials 3 \\
      --out results/a3_spectrum.csv --subsets results/a3_subsets.csv
(in zsh, write ${=F} and ${=EX})
"""
import argparse
import math
import random
import statistics
from pathlib import Path

from a1_rank_agreement import SETS, ci, common_models, common_tasks, kendall_tau_b, scores, write_csv
from load_results import dedupe, exclusions, load_rows, task_pass_rates

REF = "tb2"
SPECTRUM = ("nemotron", "terminalworld", "ceiling")
DIFFS = (("nemotron", "ceiling"), ("terminalworld", "ceiling"), ("terminalworld", "nemotron"))
SPECTRUM_COLUMNS = ["row", "n_models", "n_tasks", "tau", "tau_lo", "tau_hi", "share_gt0"]
SUBSET_COLUMNS = ["group", "subset", "n_models", "n_tasks", "tau", "tau_lo", "tau_hi", "rand_tau", "rand_lo",
                  "rand_hi", "p_low"]


def summary(values):
    """(median, lo, hi) of the non-nan values."""
    vals = [v for v in values if not math.isnan(v)]
    if not vals:
        return float("nan"), float("nan"), float("nan")
    return (statistics.median(vals), *ci(vals))


def difficulty(task_id):
    return task_id.split("__", 1)[0]


def category(task_id):
    return task_id.split("__", 1)[1].rsplit("_task", 1)[0]


def spectrum(rates, models, tasks, n_rep=10000, seed=13):
    """Per-round taus against a TB2 half, with every set cut to the half's size."""
    rng = random.Random(seed)
    k = len(tasks[REF]) // 2
    taus = {s: [] for s in SPECTRUM}
    for _ in range(n_rep):
        order = rng.sample(tasks[REF], len(tasks[REF]))
        half_a, half_b = order[:k], order[k:2 * k]
        ref = scores(rates, models, REF, half_b)
        taus["ceiling"].append(kendall_tau_b(scores(rates, models, REF, half_a), ref))
        for s in ("nemotron", "terminalworld"):
            taus[s].append(kendall_tau_b(scores(rates, models, s, rng.sample(tasks[s], k)), ref))
    rows = []
    for s in SPECTRUM:
        tau, lo, hi = summary(taus[s])
        rows.append({"row": s, "n_models": len(models), "n_tasks": f"{k}/{k}", "tau": tau, "tau_lo": lo,
                     "tau_hi": hi, "share_gt0": ""})
    for a, b in DIFFS:
        d = [x - y for x, y in zip(taus[a], taus[b]) if not (math.isnan(x) or math.isnan(y))]
        tau, lo, hi = summary(d)
        rows.append({"row": f"{a}-{b}", "n_models": len(models), "n_tasks": f"{k}/{k}", "tau": tau,
                     "tau_lo": lo, "tau_hi": hi, "share_gt0": sum(x > 0 for x in d) / len(d) if d else ""})
    return rows


def subsets(rates, models, tasks, n_rep=10000, seed=13):
    """Each Nemotron difficulty level and category against the full TB2 set (see the docstring)."""
    nem = tasks["nemotron"]
    groups = []
    for name, key in (("difficulty", difficulty), ("category", category)):
        for sub in sorted({key(t) for t in nem}):
            groups.append((name, sub, [t for t in nem if key(t) == sub]))
    ref = scores(rates, models, REF, tasks[REF])

    def tau_on(ts):
        return kendall_tau_b(scores(rates, models, "nemotron", ts), ref)

    rng = random.Random(seed)
    random_taus = {}  # subset size -> taus of random same-size sets from all of Nemotron
    rows = []
    for group, sub, ts in groups:
        n = len(ts)
        if n not in random_taus:
            random_taus[n] = [tau_on(rng.sample(nem, n)) for _ in range(n_rep)]
        boot = [tau_on([ts[rng.randrange(n)] for _ in range(n)]) for _ in range(n_rep)]
        tau = tau_on(ts)
        lo, hi = ci(boot)
        rand = [v for v in random_taus[n] if not math.isnan(v)]
        r_mid, r_lo, r_hi = summary(rand)
        rows.append({"group": group, "subset": sub, "n_models": len(models), "n_tasks": f"{n}/{len(tasks[REF])}",
                     "tau": tau, "tau_lo": lo, "tau_hi": hi, "rand_tau": r_mid, "rand_lo": r_lo,
                     "rand_hi": r_hi, "p_low": sum(v <= tau + 1e-9 for v in rand) / len(rand)})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="spectrum CSV")
    ap.add_argument("--subsets", type=Path, help="Nemotron subsets CSV")
    ap.add_argument("--exclude", action="append", type=Path, default=[],
                    help="task list to drop (repeatable), e.g. tasks/exclude_analysis.txt")
    ap.add_argument("--max-trials", type=int, default=None)
    ap.add_argument("--n-rep", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)
    rates = task_pass_rates(dedupe(load_rows(args.results)), exclusions(args.exclude), args.max_trials)
    models = common_models(rates, SETS)
    if len(models) < 3:
        raise SystemExit(f"need at least 3 models with results on {SETS}, found {models}")
    tasks = {s: common_tasks(rates, models, s) for s in SETS}

    spec = spectrum(rates, models, tasks, args.n_rep, args.seed)
    write_csv(args.out, SPECTRUM_COLUMNS, spec)
    for r in spec:
        share = f"  share>0={r['share_gt0']:.2f}" if r["share_gt0"] != "" else ""
        print(f"{r['row']:28} n={r['n_tasks']:6} tau={r['tau']:+.3f} [{r['tau_lo']:+.3f}, {r['tau_hi']:+.3f}]{share}")
    if args.subsets:
        sub = subsets(rates, models, tasks, args.n_rep, args.seed)
        write_csv(args.subsets, SUBSET_COLUMNS, sub)
        print()
        for r in sub:
            print(f"{r['group']:10} {r['subset']:22} n={r['n_tasks']:7} tau={r['tau']:.3f} "
                  f"[{r['tau_lo']:.3f}, {r['tau_hi']:.3f}]  random same size={r['rand_tau']:.3f} "
                  f"[{r['rand_lo']:.3f}, {r['rand_hi']:.3f}]  p_low={r['p_low']:.3f}")
    return spec


if __name__ == "__main__":
    main()
