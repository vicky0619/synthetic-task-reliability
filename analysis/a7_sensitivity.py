"""A7: does dropping flagged or uninformative tasks change the agreement with TB2 more than dropping
random tasks?

Each task list is dropped from a synthetic set (Nemotron, TerminalWorld) and the set is compared with
TB2 again. TB2 stays as it is: it is the reference. The comparison is the same number of tasks dropped
at random from the same set, --n-rep times. Models, tasks, scores and Kendall's tau-b are A1's
(analysis/a1_rank_agreement.py).

Lists (--list LABEL=PATH[@PREFIX], repeatable; format as tasks/exclude_analysis.txt). With @PREFIX,
only lines whose comment starts with PREFIX are used. The defaults are
  a8       results/a8_flagged.txt        tasks P3 found defective by hand (A8; 20 suspicious tasks read)
  sandbox  tasks/flag_sandbox.txt        TerminalWorld tasks the Modal sandbox blocks (E7, section 4b)
  a6       results/a6_low_disc.txt@disc  tasks with discrimination < 0.2 in A6. As docs/a6-items.md
                                         says, the list's all-fail and all-pass tasks can't change a
                                         ranking (every model scores the same on them), so only the
                                         `disc` entries are tested. A6 used these models' results on
                                         the synthetic sets (not TB2), so the test is partly circular.

Two measures, because tau on the full set already sits at its maximum (TB2 ties two models), so it
cannot rise:
  full   tau with the full TB2 set after the drop. Random: middle 95% of random drops; p_full is the
         share of random drops with tau at least as high as the list's.
  equal  tau with a TB2 half, every set cut to the half's size (39 tasks), as in A3. Each round splits
         TB2, then draws the tasks from the set without the list and from the set without a random
         drop of the same size. tau_eq and rand_eq are medians over rounds with middle 95%;
         share_better is the share of rounds where the list drop beats the random drop (ties count
         half).

Usage (same F and EX as A1, see its docstring):
  uv run python analysis/a7_sensitivity.py $F $EX --max-trials 3 --out results/a7_sensitivity.csv
(in zsh, write ${=F} and ${=EX})
"""
import argparse
import math
import random
from pathlib import Path

from a1_rank_agreement import SETS, ci, common_models, common_tasks, kendall_tau_b, scores, write_csv
from a3_spectrum import summary
from load_results import dedupe, exclusions, load_rows, task_pass_rates

REF = "tb2"
TARGETS = ("nemotron", "terminalworld")
DEFAULT_LISTS = ["a8=results/a8_flagged.txt", "sandbox=tasks/flag_sandbox.txt", "a6=results/a6_low_disc.txt@disc"]
COLUMNS = ["list", "task_set", "n_models", "n_dropped", "n_kept", "tau_full", "rand_full", "rand_full_lo",
           "rand_full_hi", "p_full", "n_eq", "tau_eq", "tau_eq_lo", "tau_eq_hi", "rand_eq", "rand_eq_lo",
           "rand_eq_hi", "share_better"]


def parse_lists(specs):
    """[(label, path, prefix)] from 'label=path' or 'label=path@prefix' strings."""
    out = []
    for spec in specs:
        label, sep, rest = spec.partition("=")
        path, _, prefix = rest.partition("@")
        if not sep or not label or not path:
            raise SystemExit(f"--list needs LABEL=PATH[@PREFIX], got {spec!r}")
        out.append((label, Path(path), prefix))
    return out


def read_list(path, prefix=""):
    """{(task_set, task_id)} from a task list; with `prefix`, only lines whose comment starts with it."""
    out = set()
    for line in Path(path).read_text().splitlines():
        entry, _, comment = line.partition("#")
        entry = entry.strip()
        if entry and comment.strip().startswith(prefix):
            task_set, task_id = entry.split("/", 1)
            out.add((task_set, task_id))
    return out


def sensitivity(rates, models, tasks, label, dropped, task_set, n_rep=10000, seed=13):
    """One row: `dropped` (task ids) removed from `task_set`, against random drops of the same size."""
    pool = tasks[task_set]
    drop = [t for t in pool if t in dropped]
    kept = [t for t in pool if t not in dropped]
    ref_full = scores(rates, models, REF, tasks[REF])
    k = len(tasks[REF]) // 2
    if len(kept) < k:
        raise SystemExit(f"{label}: only {len(kept)} {task_set} tasks left, need {k}")

    def tau(ts, ref):
        return kendall_tau_b(scores(rates, models, task_set, ts), ref)

    rng = random.Random(seed)
    tau_full = tau(kept, ref_full)
    rand_full, list_eq, rand_eq, better = [], [], [], []
    for _ in range(n_rep):
        rand_kept = rng.sample(pool, len(kept))
        rand_full.append(tau(rand_kept, ref_full))
        order = rng.sample(tasks[REF], len(tasks[REF]))
        ref_half = scores(rates, models, REF, order[k:2 * k])
        a, b = tau(rng.sample(kept, k), ref_half), tau(rng.sample(rand_kept, k), ref_half)
        list_eq.append(a)
        rand_eq.append(b)
        if not (math.isnan(a) or math.isnan(b)):
            better.append(1.0 if a > b else 0.5 if a == b else 0.0)
    full_vals = [v for v in rand_full if not math.isnan(v)]
    r_full = summary(full_vals)
    t_eq, r_eq = summary(list_eq), summary(rand_eq)
    return {"list": label, "task_set": task_set, "n_models": len(models), "n_dropped": len(drop),
            "n_kept": len(kept), "tau_full": tau_full, "rand_full": r_full[0], "rand_full_lo": r_full[1],
            "rand_full_hi": r_full[2],
            "p_full": sum(v >= tau_full - 1e-9 for v in full_vals) / len(full_vals) if full_vals else "",
            "n_eq": f"{k}/{k}", "tau_eq": t_eq[0], "tau_eq_lo": t_eq[1], "tau_eq_hi": t_eq[2],
            "rand_eq": r_eq[0], "rand_eq_lo": r_eq[1], "rand_eq_hi": r_eq[2],
            "share_better": sum(better) / len(better) if better else ""}


def baseline(rates, models, tasks, task_set, n_rep=10000, seed=13):
    """The 'none' row: nothing dropped, for reference."""
    k = len(tasks[REF]) // 2
    rng = random.Random(seed)
    eq = []
    for _ in range(n_rep):
        order = rng.sample(tasks[REF], len(tasks[REF]))
        eq.append(kendall_tau_b(scores(rates, models, task_set, rng.sample(tasks[task_set], k)),
                                scores(rates, models, REF, order[k:2 * k])))
    t = summary(eq)
    full = kendall_tau_b(scores(rates, models, task_set, tasks[task_set]),
                         scores(rates, models, REF, tasks[REF]))
    return {"list": "none", "task_set": task_set, "n_models": len(models), "n_dropped": 0,
            "n_kept": len(tasks[task_set]), "tau_full": full, "rand_full": "", "rand_full_lo": "",
            "rand_full_hi": "", "p_full": "", "n_eq": f"{k}/{k}", "tau_eq": t[0], "tau_eq_lo": t[1],
            "tau_eq_hi": t[2], "rand_eq": "", "rand_eq_lo": "", "rand_eq_hi": "", "share_better": ""}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude", action="append", type=Path, default=[],
                    help="task list to drop everywhere first (repeatable), e.g. tasks/exclude_analysis.txt")
    ap.add_argument("--list", action="append", dest="lists", default=None,
                    help=f"LABEL=PATH[@PREFIX] task list to test (repeatable); default {' '.join(DEFAULT_LISTS)}")
    ap.add_argument("--max-trials", type=int, default=None)
    ap.add_argument("--n-rep", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)
    rates = task_pass_rates(dedupe(load_rows(args.results)), exclusions(args.exclude), args.max_trials)
    models = common_models(rates, SETS)
    if len(models) < 3:
        raise SystemExit(f"need at least 3 models with results on {SETS}, found {models}")
    tasks = {s: common_tasks(rates, models, s) for s in SETS}

    out = []
    for task_set in TARGETS:
        out.append(baseline(rates, models, tasks, task_set, args.n_rep, args.seed))
        for label, path, prefix in parse_lists(args.lists or DEFAULT_LISTS):
            dropped = {t for s, t in read_list(path, prefix) if s == task_set} & set(tasks[task_set])
            if dropped:
                out.append(sensitivity(rates, models, tasks, label, dropped, task_set, args.n_rep, args.seed))
    write_csv(args.out, COLUMNS, out)
    for r in out:
        line = (f"{r['task_set']:14} {r['list']:8} drop={r['n_dropped']:3} kept={r['n_kept']:3}  "
                f"full={r['tau_full']:.3f}")
        if r["list"] != "none":
            line += f" (random {r['rand_full']:.3f}, p={r['p_full']:.2f})"
        line += f"  equal={r['tau_eq']:.3f} [{r['tau_eq_lo']:.3f}, {r['tau_eq_hi']:.3f}]"
        if r["list"] != "none":
            line += f" (random {r['rand_eq']:.3f}, better in {r['share_better']:.0%})"
        print(line)
    return out


if __name__ == "__main__":
    main()
