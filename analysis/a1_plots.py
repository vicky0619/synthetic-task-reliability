"""Figure for A1 (ranking agreement between task sets).

Reads the CSVs written by a1_rank_agreement.py (commands in its docstring) and writes
figures/a1_ranking.png:
  (a) each model's task-mean pass rate on TB2, TerminalWorld and Nemotron (shared tasks per set);
      a line crossing another between two sets is a swapped pair. Models in a swapped pair (any two
      sets) are drawn in colour, every other model in grey.
  (b) Kendall's tau between each pair of sets, 95% bootstrap CI over tasks.

Usage (from the repo root; matplotlib is not a project dependency):
  uv run --with matplotlib python analysis/a1_plots.py
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SET_LABEL = {"nemotron": "Nemotron\n(synthetic)", "terminalworld": "TerminalWorld\n(verified)",
             "tb2": "TB2\n(human-written)"}
SET_ORDER = ["tb2", "terminalworld", "nemotron"]  # least to most synthetic, left to right
PAIR_ORDER = ["nemotron-tb2", "terminalworld-tb2", "nemotron-terminalworld"]
MODEL_LABEL = {"deepseek-v3.2": "DeepSeek-V3.2", "gpt-oss-120b": "gpt-oss-120b", "gpt-oss-20b": "gpt-oss-20b",
               "qwen3-8b": "Qwen3-8B", "qwen3.5-9b": "Qwen3.5-9B", "nemotron-terminal-8b": "Nemotron-Terminal-8B"}

# Same palette and style as a4_a5_plots.py (dataviz reference slots 1-2, validated; neutral inks).
BLUE, ORANGE = "#2a78d6", "#eb6834"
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


def f(x):
    return float(x) if x not in ("", None) else float("nan")


def label_pair(pair):
    a, b = pair.split("-")
    name = {"nemotron": "Nemotron", "terminalworld": "TerminalWorld", "tb2": "TB2"}
    return f"{name[a]} vs {name[b]}"


def swapped_models(pair_rows):
    """Models named in the `swapped` column of any pair (e.g. {'gpt-oss-20b', 'qwen3-8b'})."""
    out = set()
    for row in pair_rows:
        for item in (row["swapped"].split("; ") if row["swapped"] else []):
            out |= set(item.split(" ", 1)[0].split(">"))
    return out


def scores_panel(ax, score_rows, highlight):
    sets = [s for s in SET_ORDER if any(r["task_set"] == s for r in score_rows)]
    p = {(r["model"], r["task_set"]): f(r["score"]) for r in score_rows}
    n = {r["task_set"]: r["n_tasks"] for r in score_rows}
    models = sorted({r["model"] for r in score_rows})
    colors = dict(zip(sorted(highlight), (BLUE, ORANGE)))
    xs = list(range(len(sets)))
    # Direct labels at the right end, nudged apart so close lines do not collide.
    placed, min_gap = {}, 0.026
    for y, m in sorted((p[(m, sets[-1])], m) for m in models):
        placed[m] = max(y, max(placed.values(), default=-1) + min_gap)
    for m in models:
        hi = m in colors
        ax.plot(xs, [p[(m, s)] for s in sets], color=colors.get(m, MUTED), lw=2.5 if hi else 1.6,
                zorder=3 if hi else 2, marker="o", ms=7 if hi else 5, markeredgecolor="white",
                markeredgewidth=1.2)
        ax.annotate(MODEL_LABEL.get(m, m), (xs[-1], placed[m]), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK if hi else INK2, fontweight="bold" if hi else "normal")
    ax.set_xticks(xs, [f"{SET_LABEL[s]}\nn={n[s]}" for s in sets])
    ax.set_xlim(-0.2, xs[-1] + 0.2)
    ax.set_ylim(0, None)
    ax.set_ylabel("Task-mean pass rate")
    ax.set_title("(a) Model scores per task set (shared tasks)", loc="left", fontsize=10, color=INK)
    ax.grid(axis="x", visible=False)


def tau_panel(ax, rows):
    by = {r["pair"]: r for r in rows}
    pairs = [p for p in PAIR_ORDER if p in by]
    for i, p in enumerate(pairs):
        r = by[p]
        t, lo, hi = f(r["tau"]), f(r["tau_lo"]), f(r["tau_hi"])
        ax.errorbar(t, i, xerr=[[t - lo], [hi - t]], fmt="o", color=INK, ms=6, capsize=3, lw=1.5)
        ax.annotate(f"{t:.2f}", (t, i), xytext=(0, 8), textcoords="offset points", ha="center",
                    fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(pairs)), [label_pair(p) for p in pairs])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Kendall's τ between the two rankings, 95% CI\n(1 = same order)")
    ax.set_title("(b) Ranking agreement", loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", visible=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", type=Path, default=ROOT / "results/a1_model_scores.csv")
    ap.add_argument("--agreement", type=Path, default=ROOT / "results/a1_rank_agreement.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "figures/a1_ranking.png")
    args = ap.parse_args(argv)
    rows = read(args.agreement)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    scores_panel(ax1, read(args.scores), swapped_models(rows))
    tau_panel(ax2, rows)
    fig.suptitle("A1: Do the synthetic task sets rank the models like TB2?", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
