"""A6 figures from results/a6_*.csv (see analysis/a6_items.py and docs/a6-items.md).

matplotlib is not a project dependency, so run with it added for this command only:
  uv run --with matplotlib python analysis/a6_plots.py --out figures

Figures use the first-trial results (results/a6_*.trial1.csv) so the three sets are compared at
equal trials, and the `common` label (the 6 models with results on all three sets).
"""
import argparse
import csv
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SETS = [("nemotron", "Nemotron"), ("terminalworld", "TerminalWorld"), ("tb2", "TB2 (78 stable)")]
# Categorical slots 1-3 of the reference palette (validated all-pairs in light mode).
COLOR = {"nemotron": "#2a78d6", "terminalworld": "#eb6834", "tb2": "#1baf7a"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
LOW_DISC = 0.2


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
        "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    })


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(v):
    return float(v) if v not in ("", None) else None


def fig_summary(summary, out):
    """Three panels (pass rate, all-fail share, mean discrimination): one dot + 95% CI per set."""
    rows = {r["task_set"]: r for r in summary if r["label"] == "common" and r["stratum"] == "all"}
    metrics = [("mean_p", "Mean pass rate"), ("all_fail", "Share of tasks no model passes"),
               ("mean_disc", "Mean discrimination")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
    ys = list(range(len(SETS)))[::-1]
    for ax, (key, title) in zip(axes, metrics):
        for y, (s, name) in zip(ys, SETS):
            r = rows[s]
            v, lo, hi = num(r[key]), num(r[f"{key}_lo"]), num(r[f"{key}_hi"])
            ax.plot([lo, hi], [y, y], color=COLOR[s], linewidth=2, solid_capstyle="round", zorder=2)
            ax.plot(v, y, "o", markersize=9, color=COLOR[s], markeredgecolor=SURFACE, markeredgewidth=1,
                    zorder=3)
            ax.annotate(f"{v:.2f}", (v, y), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(SETS) - 0.4)
    axes[0].set_yticks(ys, [name for _, name in SETS])
    for t in axes[0].get_yticklabels():
        t.set_color(INK)
    fig.text(0.01, 0.01, "6 models, first trial per task; lines are 95% bootstrap CIs over tasks.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_disc_hist(items, out):
    """Discrimination distribution per set (small multiples), with the count it is undefined for."""
    fig, axes = plt.subplots(3, 1, figsize=(6.5, 6), sharex=True)
    bins = [i / 10 for i in range(-10, 11)]
    for ax, (s, name) in zip(axes, SETS):
        rows = [r for r in items if r["label"] == "common" and r["task_set"] == s]
        discs = [num(r["disc"]) for r in rows if r["disc"]]
        undefined = len(rows) - len(discs)
        ax.hist(discs, bins=bins, color=COLOR[s], edgecolor=SURFACE, linewidth=2)
        ax.axvline(LOW_DISC, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_title(f"{name}: defined for {len(discs)} of {len(rows)} tasks", fontsize=10)
        ax.text(0.01, 0.92, f"undefined (all models equal): {undefined}", transform=ax.transAxes,
                fontsize=8.5, color=INK2, va="top")
        ax.set_ylabel("Tasks")
        ax.grid(axis="x", visible=False)
    axes[0].text(LOW_DISC, axes[0].get_ylim()[1], f" low < {LOW_DISC}", color=INK2, fontsize=8.5, va="top")
    axes[-1].set_xlabel("Discrimination (item-rest correlation over models)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_scatter(items, out):
    """Difficulty against discrimination, one panel per set."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, (s, name) in zip(axes, SETS):
        rows = [r for r in items if r["label"] == "common" and r["task_set"] == s and r["disc"]]
        # Pass rates come in steps of 1/6, so jitter horizontally to show overlapping tasks.
        rng = random.Random(0)
        ax.scatter([num(r["p"]) + rng.uniform(-0.03, 0.03) for r in rows], [num(r["disc"]) for r in rows],
                   s=20, color=COLOR[s], edgecolors=SURFACE, linewidths=0.6, alpha=0.65)
        ax.text(0.98, 0.03, f"n = {len(rows)}", transform=ax.transAxes, ha="right", fontsize=8.5, color=INK2)
        ax.axhline(LOW_DISC, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.axhline(0, color=GRID, linewidth=1)
        ax.set_title(name, fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Pass rate (mean over models)")
    axes[0].set_ylabel("Discrimination")
    axes[0].set_ylim(-1.05, 1.05)
    fig.text(0.01, 0.01, "Tasks with defined discrimination only; points jittered horizontally; dashed line: low-discrimination cutoff 0.2.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_nemotron_categories(summary, out):
    """Nemotron: share of tasks no model passes, per category, sorted."""
    rows = [r for r in summary if r["label"] == "common" and r["task_set"] == "nemotron"
            and r["stratum"].startswith(("category=", "difficulty="))]
    cats = sorted((r for r in rows if r["stratum"].startswith("category=")), key=lambda r: num(r["all_fail"]))
    diffs = [r for r in rows if r["stratum"].startswith("difficulty=")]
    order = diffs + cats
    labels = [r["stratum"].split("=", 1)[1].replace("_", " ") + (" (all)" if r in diffs else "")
              for r in order]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ys = range(len(order))
    for y, r in zip(ys, order):
        v, lo, hi = num(r["all_fail"]), num(r["all_fail_lo"]), num(r["all_fail_hi"])
        ax.barh(y, v, height=0.6, color=COLOR["nemotron"] if r in cats else "#1c5cab")
        ax.plot([lo, hi], [y, y], color=INK2, linewidth=1)
        ax.text(1.0, y, f"{v:.0%}  (n={r['n_tasks']})", va="center", ha="right", fontsize=8.5, color=INK)
    ax.set_yticks(list(ys), labels)
    ax.axhline(len(diffs) - 0.5, color=GRID, linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of tasks no model passes (95% CI)")
    ax.set_title("Nemotron: all-fail share by difficulty and category")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", default="results/a6_items.trial1.csv")
    ap.add_argument("--summary", default="results/a6_summary.trial1.csv")
    ap.add_argument("--out", type=Path, default=Path("figures"))
    args = ap.parse_args(argv)
    style()
    args.out.mkdir(parents=True, exist_ok=True)
    items, summary = read(args.items), read(args.summary)
    fig_summary(summary, args.out / "a6_summary.png")
    fig_disc_hist(items, args.out / "a6_discrimination.png")
    fig_scatter(items, args.out / "a6_difficulty_vs_discrimination.png")
    fig_nemotron_categories(summary, args.out / "a6_nemotron_categories.png")
    print("wrote", ", ".join(sorted(p.name for p in args.out.glob("a6_*.png"))))


if __name__ == "__main__":
    main()
