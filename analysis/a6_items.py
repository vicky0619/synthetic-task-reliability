"""A6: task difficulty, all-pass / all-fail shares and item discrimination.

Per task, using every model that has a result for it:
  rate(m, t)    pass rate of model m on task t, averaged over trials
  p             difficulty: mean of rate(m, t) over models (each model counts once,
                whatever its trial count)
  all_fail      every model has rate 0;  all_pass: every model has rate 1
  solved_by_all every model passed at least one trial
  disc          item-rest correlation: Pearson correlation over models between rate(m, t) and
                the model's mean rate on the other tasks of the same set (leave-one-out, so the
                task does not correlate with itself). Undefined (blank) when all models have the
                same rate on the task. Only synthetic or only TB2 scores are used for the rest score,
                so discrimination is never defined through the TB2 ranking (plan note f).
  ul_diff       mean rate of the stronger half of the models (by rest score) minus the weaker half
  low_disc      disc < LOW_DISC (0.2), or disc undefined (the task cannot separate any models)

Model sets ("label"):
  common  models with results on all three task sets, so the sets are compared on the same models
  all     every model with results on that set (written only when it differs from `common`)

Summary rows per label and task set (and per Nemotron difficulty and category) give the mean p,
the shares above and the mean disc, with 95% bootstrap CIs over tasks.

Pass explicit result files, not all of results/: the per-run DeepSeek-V3.2 files repeat rows that
results/e4_deepseek-v3.2.csv already merges, and load_results.dedupe() would count them as extra trials.

Usage:
  python analysis/a6_items.py \
      results/e4_deepseek-v3.2.csv results/e4_gpt-oss-120b.csv results/e4_gpt-oss-20b.csv \
      results/e4_qwen3.5-9b.csv results/e6_*.csv results/tb2_public.csv results/e5_tb2*.csv \
      --exclude tasks/exclude_analysis.txt --exclude tasks/tb2_unstable.txt \
      --out results/a6_items.csv --summary results/a6_summary.csv --low results/a6_low_disc.txt
"""
import argparse
import csv
import math
import random
import re
from collections import defaultdict
from pathlib import Path

from load_results import dedupe, exclusions, load_rows, mean, task_pass_rates

SETS = ("nemotron", "terminalworld", "tb2")
LOW_DISC = 0.2
MIN_MODELS = 4  # fewer models than this: discrimination is not computed
NEMOTRON_ID = re.compile(r"^(?P<difficulty>[a-z]+)__(?P<category>.+)_task_\d+$")
ITEM_COLUMNS = ["label", "task_set", "task_id", "difficulty", "category", "n_models", "p", "all_pass",
                "all_fail", "solved_by_all", "disc", "ul_diff", "low_disc", "rates"]
SUMMARY_COLUMNS = ["label", "task_set", "stratum", "n_models", "n_tasks", "mean_p", "mean_p_lo", "mean_p_hi",
                   "all_pass", "all_pass_lo", "all_pass_hi", "all_fail", "all_fail_lo", "all_fail_hi",
                   "solved_by_all", "n_disc", "mean_disc", "mean_disc_lo", "mean_disc_hi",
                   "low_disc", "low_disc_lo", "low_disc_hi", "neg_disc"]


def strata(task_set, task_id):
    """(difficulty, category) for Nemotron task IDs like 'easy__data_querying_task_3238', else ('', '')."""
    m = NEMOTRON_ID.match(task_id) if task_set == "nemotron" else None
    return (m["difficulty"], m["category"]) if m else ("", "")


def pearson(xs, ys):
    """Pearson correlation, or None if either side has no variance."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 1e-12 or syy <= 1e-12:
        return None
    return sxy / math.sqrt(sxx * syy)


def item_stats(by_model, min_models=MIN_MODELS):
    """One dict per task from {model: {task_id: rate}} (one task set)."""
    totals = {m: (sum(r.values()), len(r)) for m, r in by_model.items()}
    tasks = sorted({t for r in by_model.values() for t in r})
    items = []
    for t in tasks:
        models = sorted(m for m in by_model if t in by_model[m])
        rates = [by_model[m][t] for m in models]
        # Mean rate on the other tasks (models with only this task have no rest score).
        rest = {m: (totals[m][0] - by_model[m][t]) / (totals[m][1] - 1)
                for m in models if totals[m][1] > 1}
        disc = ul = None
        if len(rest) >= min_models:
            ms = sorted(rest)
            disc = pearson([by_model[m][t] for m in ms], [rest[m] for m in ms])
            ranked = sorted(ms, key=lambda m: rest[m])
            half = len(ranked) // 2
            ul = mean(by_model[m][t] for m in ranked[-half:]) - mean(by_model[m][t] for m in ranked[:half])
        items.append({
            "task_id": t, "n_models": len(models), "p": mean(rates),
            "all_pass": all(r == 1 for r in rates), "all_fail": all(r == 0 for r in rates),
            "solved_by_all": all(r > 0 for r in rates),
            "disc": disc, "ul_diff": ul,
            "low_disc": disc is None or disc < LOW_DISC,
            "rates": ";".join(f"{m}:{by_model[m][t]:.2f}" for m in models),
        })
    return items


def _share(items, key):
    return mean(1.0 if it[key] else 0.0 for it in items)


def _point(items):
    discs = [it["disc"] for it in items if it["disc"] is not None]
    return {"mean_p": mean(it["p"] for it in items), "all_pass": _share(items, "all_pass"),
            "all_fail": _share(items, "all_fail"), "mean_disc": mean(discs),
            "low_disc": _share(items, "low_disc")}


def summarize(items, n_boot=2000, seed=0):
    """Point estimates and 95% percentile bootstrap CIs over tasks."""
    point = _point(items)
    rng = random.Random(seed)
    boots = defaultdict(list)
    for _ in range(n_boot if items else 0):
        sample = [items[rng.randrange(len(items))] for _ in items]
        for k, v in _point(sample).items():
            if not math.isnan(v):
                boots[k].append(v)
    discs = [it["disc"] for it in items if it["disc"] is not None]
    out = {"n_tasks": len(items), "solved_by_all": _share(items, "solved_by_all"),
           "n_disc": len(discs), "neg_disc": mean(1.0 if d < 0 else 0.0 for d in discs)}
    for k, v in point.items():
        b = sorted(boots[k])
        out[k] = v
        out[f"{k}_lo"] = b[int(0.025 * len(b))] if b else None
        out[f"{k}_hi"] = b[min(int(0.975 * len(b)), len(b) - 1)] if b else None
    return out


def model_sets(rates):
    """{label: {task_set: [models]}}: 'common' (models on every set) and 'all' where it differs."""
    by_set = {s: sorted(m for (m, ts) in rates if ts == s) for s in SETS}
    present = [s for s in SETS if by_set[s]]
    common = sorted(set.intersection(*(set(by_set[s]) for s in present))) if present else []
    out = {"common": {s: common for s in present}}
    differs = {s: by_set[s] for s in present if by_set[s] != common}
    if differs:
        out["all"] = differs
    return out


def analyse(rates, n_boot=2000, seed=0):
    """(item rows, summary rows) for every label and task set."""
    item_rows, summary_rows = [], []
    for label, sets in model_sets(rates).items():
        for task_set, models in sets.items():
            items = item_stats({m: rates[(m, task_set)] for m in models})
            for it in items:
                it["difficulty"], it["category"] = strata(task_set, it["task_id"])
                item_rows.append({"label": label, "task_set": task_set, **it})
            groups = {"all": items}
            for key in ("difficulty", "category"):
                for value in sorted({it[key] for it in items if it[key]}):
                    groups[f"{key}={value}"] = [it for it in items if it[key] == value]
            for stratum, group in groups.items():
                summary_rows.append({"label": label, "task_set": task_set, "stratum": stratum,
                                     "n_models": len(models), **summarize(group, n_boot, seed)})
    return item_rows, summary_rows


def _fmt(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return "" if math.isnan(v) else round(v, 4)
    return "" if v is None else v


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows({k: _fmt(r.get(k)) for k in columns} for r in rows)


def low_disc_lines(item_rows, label="common"):
    """'<task_set>/<task_id>  # reason' for A7, in the format of tasks/exclude_analysis.txt."""
    lines = []
    for r in item_rows:
        if r["label"] != label or not r["low_disc"]:
            continue
        if r["disc"] is not None:
            why = f"disc {r['disc']:.2f}"
        else:
            why = "all models fail" if r["all_fail"] else "all models pass" if r["all_pass"] else \
                "all models have the same rate" if r["n_models"] >= MIN_MODELS else "too few models"
        lines.append(f"{r['task_set']}/{r['task_id']}  # {why}")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", nargs="+", type=Path, help="result CSVs (collector format)")
    ap.add_argument("--exclude", action="append", default=[], help="task list file to drop (repeatable)")
    ap.add_argument("--max-trials", type=int, help="use trials 1..n only")
    ap.add_argument("--out", type=Path, required=True, help="per-task CSV")
    ap.add_argument("--summary", type=Path, required=True, help="per-set summary CSV")
    ap.add_argument("--low", type=Path, help="low-discrimination task list for A7")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rows = dedupe(load_rows(args.results))
    rates = task_pass_rates(rows, exclusions(args.exclude), args.max_trials)
    item_rows, summary_rows = analyse(rates, args.n_boot, args.seed)
    write_csv(args.out, ITEM_COLUMNS, item_rows)
    write_csv(args.summary, SUMMARY_COLUMNS, summary_rows)
    if args.low:
        lines = low_disc_lines(item_rows)
        args.low.write_text("# Low-discrimination tasks from A6 (label 'common'): disc < "
                            f"{LOW_DISC} or undefined. Format: <task_set>/<task_id>  # reason\n"
                            + "".join(l + "\n" for l in lines))
    for r in summary_rows:
        if r["stratum"] != "all":
            continue
        print(f"{r['label']:6} {r['task_set']:13} models {r['n_models']} tasks {r['n_tasks']:3}  "
              f"p {r['mean_p']:.3f}  all-pass {r['all_pass']:.3f}  all-fail {r['all_fail']:.3f}  "
              f"disc {r['mean_disc']:.3f} [{r['mean_disc_lo']:.3f}, {r['mean_disc_hi']:.3f}]  "
              f"low {r['low_disc']:.3f}")


if __name__ == "__main__":
    main()
