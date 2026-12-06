"""Figure for A2 (baselines for the ranking agreement): the report's Fig. 2.

Reads results/a2_baselines.csv (written by a2_baselines.py, command in its docstring) and writes
figures/a2_baselines.png: Kendall's tau with TB2 for each comparison, bottom to top from chance
(floor) through the cheap benchmark (E8) and the two task sets to TB2 against itself (ceiling).
Points are the estimate, bars the 95% interval (bootstrap for E8 and the sets; the middle 95% of
orderings for the floor and of splits for the ceiling).

Usage (from the repo root; matplotlib is not a project dependency):
  uv run --with matplotlib python analysis/a2_plots.py
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# Bottom to top. (pair in a2_baselines.csv, label, colour)
BLUE = "#2a78d6"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#a3a29c", "#e6e5e1"
ROWS = [
    ("random-tb2", "Floor: random order", MUTED),
    ("e8-tb2", "Proxy: E8 (single-turn coding)", INK2),
    ("terminalworld-tb2", "TerminalWorld (verified)", BLUE),
    ("nemotron-tb2", "Nemotron (synthetic)", BLUE),
    ("tb2half-tb2half", "Ceiling: TB2 half vs half", MUTED),
]

# Same style as a1_plots.py and a4_a5_plots.py.
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150,
    "savefig.bbox": "tight", "legend.frameon": False,
})


def read(path):
    with open(path, newline="") as f:
        return {r["pair"]: r for r in csv.DictReader(f)}


def detail(r):
    """Second label line: task counts and, where it applies, the permutation p-value."""
    bits = []
    if r["n_tasks"]:
        bits.append(f"n={r['n_tasks']}")
    if r["p_perm"]:
        bits.append(f"p={float(r['p_perm']):.3f}")
    return ", ".join(bits)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baselines", type=Path, default=ROOT / "results/a2_baselines.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "figures/a2_baselines.png")
    args = ap.parse_args(argv)
    by = read(args.baselines)
    rows = [(by[p], label, col) for p, label, col in ROWS if p in by]

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, (r, _, col) in enumerate(rows):
        t, lo, hi = float(r["tau"]), float(r["tau_lo"]), float(r["tau_hi"])
        ax.errorbar(t, i, xerr=[[t - lo], [hi - t]], fmt="o", color=col, ms=7, capsize=3, lw=1.8,
                    markeredgecolor="white", markeredgewidth=1.2, zorder=3)
        ax.annotate(f"{t:.2f}", (t, i), xytext=(0, 8), textcoords="offset points", ha="center",
                    fontsize=8.5, color=INK2)
    ax.axvline(0, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.set_yticks(range(len(rows)), [f"{label}\n{detail(r)}" if detail(r) else label
                                     for r, label, _ in rows], fontsize=9)
    for tick, (_, _, col) in zip(ax.get_yticklabels(), rows):
        tick.set_color(INK if col == BLUE else INK2)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-1.02, 1.05)
    ax.set_xlabel("Kendall's τ with TB2's model ranking, 95% interval  (1 = same order, 0 = chance)")
    ax.set_title(f"A2: Synthetic sets agree with TB2 about as well as TB2 agrees with itself "
                 f"({rows[0][0]['n_models']} models)", loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
