"""Figure for A3 (spectrum and Nemotron subsets).

Reads the CSVs written by a3_spectrum.py (command in its docstring) and writes figures/a3_spectrum.png:
  (a) tau with a TB2 half for Nemotron, TerminalWorld and the other TB2 half, every set cut to the
      same number of tasks: median and middle 95% over random draws.
  (b) tau with the full TB2 set for each Nemotron difficulty level and category, with its 95%
      bootstrap CI. The grey band is the middle 95% for random Nemotron sets of the same size; a
      subset outside it ranks the models unlike Nemotron as a whole. Subsets with p_low < 0.05 are
      drawn in orange.

Usage (from the repo root; matplotlib is not a project dependency):
  uv run --with matplotlib python analysis/a3_plots.py
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SPECTRUM = [("nemotron", "Nemotron (synthetic)"), ("terminalworld", "TerminalWorld (verified)"),
            ("ceiling", "Other TB2 half (ceiling)")]

# Same palette and style as a1_plots.py and a2_plots.py.
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#a3a29c", "#e6e5e1"
BAND = "#efeeea"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150,
    "savefig.bbox": "tight", "legend.frameon": False,
})


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def point(ax, y, t, lo, hi, col, label=True):
    ax.errorbar(t, y, xerr=[[t - lo], [hi - t]], fmt="o", color=col, ms=6, capsize=3, lw=1.6,
                markeredgecolor="white", markeredgewidth=1.0, zorder=3)
    if label:
        ax.annotate(f"{t:.2f}", (t, y), xytext=(0, 7), textcoords="offset points", ha="center",
                    fontsize=8, color=INK2, zorder=4,
                    bbox={"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none"})


def spectrum_panel(ax, rows):
    by = {r["row"]: r for r in rows}
    items = [(by[k], label) for k, label in SPECTRUM if k in by]
    for i, (r, _) in enumerate(items):
        point(ax, i, float(r["tau"]), float(r["tau_lo"]), float(r["tau_hi"]),
              MUTED if r["row"] == "ceiling" else BLUE)
    ax.set_yticks(range(len(items)), [label for _, label in items])
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.invert_yaxis()
    ax.set_xlim(-0.05, 1.05)
    k = items[0][0]["n_tasks"].split("/")[0]
    ax.set_xlabel(f"τ with a TB2 half, {k} vs {k} tasks\n(median, middle 95% of draws)")
    ax.set_title("(a) Spectrum at equal size", loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", visible=False)


def subsets_panel(ax, rows):
    diff = [r for r in rows if r["group"] == "difficulty"]
    cats = sorted((r for r in rows if r["group"] == "category"), key=lambda r: -float(r["tau"]))
    items = diff + cats
    for i, r in enumerate(items):
        ax.add_patch(plt.Rectangle((float(r["rand_lo"]), i - 0.32), float(r["rand_hi"]) - float(r["rand_lo"]),
                                   0.64, color=BAND, lw=0, zorder=1))
        flagged = float(r["p_low"]) < 0.05
        point(ax, i, float(r["tau"]), float(r["tau_lo"]), float(r["tau_hi"]), ORANGE if flagged else BLUE)
    labels = [f"{r['subset'].replace('_', ' ')} (n={r['n_tasks'].split('/')[0]})" for r in items]
    ax.set_yticks(range(len(items)), labels, fontsize=9)
    for tick, r in zip(ax.get_yticklabels(), items):
        if float(r["p_low"]) < 0.05:
            tick.set_color(INK)
            tick.set_fontweight("bold")
    ax.axhline(len(diff) - 0.5, color=MUTED, lw=0.8, zorder=2)
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.invert_yaxis()
    ax.set_xlim(-0.05, 1.05)
    ax.set_xlabel("τ with the full TB2 set, 95% bootstrap CI\n(grey band: random Nemotron sets of the same size)")
    ax.set_title("(b) Nemotron by difficulty and category", loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", visible=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spectrum", type=Path, default=ROOT / "results/a3_spectrum.csv")
    ap.add_argument("--subsets", type=Path, default=ROOT / "results/a3_subsets.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "figures/a3_spectrum.png")
    args = ap.parse_args(argv)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    spectrum_panel(ax1, read(args.spectrum))
    subsets_panel(ax2, read(args.subsets))
    fig.suptitle("A3: Agreement with TB2 does not rise along the spectrum; one Nemotron category stands out",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
