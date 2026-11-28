"""Figure for A7 (sensitivity to dropping flagged or uninformative tasks).

Reads results/a7_sensitivity.csv (written by a7_sensitivity.py, command in its docstring) and writes
figures/a7_sensitivity.png: one panel per synthetic set. Each row is a task list. Blue: tau with a TB2
half after dropping the list, every set cut to the half's size (median, middle 95% of rounds). Grey:
the same after dropping as many random tasks. The right-hand number is the share of rounds where
dropping the list beats dropping random tasks (50% = no better than random).

Usage (from the repo root; matplotlib is not a project dependency):
  uv run --with matplotlib python analysis/a7_plots.py
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SETS = [("nemotron", "Nemotron"), ("terminalworld", "TerminalWorld")]
LABELS = {"none": "Nothing dropped", "a8": "A8: defective (by hand)", "sandbox": "Sandbox-blocked",
          "a6": "A6: low discrimination"}

# Same palette and style as a1_plots.py, a2_plots.py and a3_plots.py.
BLUE = "#2a78d6"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#a3a29c", "#e6e5e1"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150,
    "savefig.bbox": "tight", "legend.frameon": False,
})


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def bar(ax, y, t, lo, hi, col, hollow=False, label=None):
    ax.errorbar(t, y, xerr=[[t - lo], [hi - t]], fmt="o", color=col, ms=6, capsize=3, lw=1.6,
                markerfacecolor="white" if hollow else col, markeredgecolor=col if hollow else "white",
                markeredgewidth=1.4 if hollow else 1.0, zorder=3, label=label)


def panel(ax, rows, title):
    for i, r in enumerate(rows):
        f = lambda k: float(r[k])  # noqa: E731
        if r["list"] == "none":
            bar(ax, i, f("tau_eq"), f("tau_eq_lo"), f("tau_eq_hi"), INK2)
        else:
            bar(ax, i - 0.14, f("tau_eq"), f("tau_eq_lo"), f("tau_eq_hi"), BLUE,
                label="Drop the list" if i == 1 else None)
            bar(ax, i + 0.14, f("rand_eq"), f("rand_eq_lo"), f("rand_eq_hi"), MUTED, hollow=True,
                label="Drop as many random tasks" if i == 1 else None)
            ax.annotate(f"{float(r['share_better']):.0%}", (1.0, i), xytext=(10, 0), textcoords="offset points",
                        xycoords=("axes fraction", "data"), va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [f"{LABELS.get(r['list'], r['list'])}\n"
                                     f"{'n=' + r['n_kept'] if r['list'] == 'none' else '−' + r['n_dropped'] + ' tasks'}"
                                     for r in rows], fontsize=9)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.invert_yaxis()
    ax.set_xlim(0.2, 1.03)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.annotate("beats\nrandom", (1.0, -0.5), xytext=(10, 0), textcoords="offset points",
                xycoords=("axes fraction", "data"), va="center", fontsize=8, color=INK2)
    ax.grid(axis="y", visible=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sensitivity", type=Path, default=ROOT / "results/a7_sensitivity.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "figures/a7_sensitivity.png")
    args = ap.parse_args(argv)
    rows = read(args.sensitivity)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), sharex=True)
    for ax, (key, title) in zip(axes, SETS):
        panel(ax, [r for r in rows if r["task_set"] == key], f"({'ab'[SETS.index((key, title))]}) {title}")
    k = rows[0]["n_eq"].split("/")[0]
    fig.supxlabel(f"τ with a TB2 half, {k} vs {k} tasks (median, middle 95% of rounds)", fontsize=10, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, fontsize=8.5, bbox_to_anchor=(1.0, 0.95))
    fig.suptitle("A7: Dropping flagged or low-discrimination tasks changes agreement with TB2 "
                 "little more than dropping random ones", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
