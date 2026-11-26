"""A9 figure from results/a9_summary.csv (see analysis/a9_failures.py and docs/a9-failures.md).

  uv run --with matplotlib python analysis/a9_plots.py --out figures
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SETS = [("nemotron", "Nemotron"), ("terminalworld", "TerminalWorld"), ("tb2", "TB2 (78 stable)")]
MODELS = ["deepseek-v3.2", "gpt-oss-120b", "gpt-oss-20b", "qwen3.5-9b", "nemotron-terminal-8b", "qwen3-8b"]
# Outcome -> (label, color). Categorical slots of the reference palette; "no score" is neutral.
SEGMENTS = [
    ("pass", "Pass", "#1baf7a"),
    ("wrong_output", "Wrong output", "#2a78d6"),
    ("timeout", "Timeout", "#eb6834"),
    ("turn_limit", "Step limit (200)", "#eda100"),
    ("no_score", "No score", "#b9b8b2"),
]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def read(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["share_no_score"] = sum(float(r[f"share_{k}"]) for k in
                                  ("no_score_timeout", "no_score_env", "no_score_infra", "unknown"))
    return rows


def fig_outcomes(rows, out):
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
        "xtick.color": INK2, "ytick.color": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False,
    })
    panels = []
    for s, name in SETS:
        sel = [r for r in rows if r["task_set"] == s]
        sel.sort(key=lambda r: (MODELS.index(r["model"]) if r["model"] in MODELS else 99, r["source"]))
        panels.append((name, sel))
    heights = [max(len(sel), 1) for _, sel in panels]
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 0.42 * sum(heights) + 2.2),
                             gridspec_kw={"height_ratios": heights})
    for ax, (name, sel) in zip(axes, panels):
        for y, r in enumerate(sel):
            left = 0.0
            for key, _, color in SEGMENTS:
                w = float(r[f"share_{key}"])
                if w <= 0:
                    continue
                ax.barh(y, w, left=left, height=0.62, color=color, edgecolor=SURFACE, linewidth=2)
                if w >= 0.08:
                    ax.text(left + w / 2, y, f"{w:.0%}", ha="center", va="center", fontsize=8,
                            color="white" if key in ("wrong_output",) else INK)
                left += w
            ax.text(1.01, y, f"n={r['n_trials']}", va="center", fontsize=8, color=INK2)
        labels = [r["model"] + (" (public)" if r["source"] == "public" else "") for r in sel]
        ax.set_yticks(range(len(sel)), labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.tick_params(axis="y", length=0)
        ax.set_title(name)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(False)
    axes[-1].set_xlabel("Share of trials")
    handles = [matplotlib.patches.Patch(color=c, label=l) for _, l, c in SEGMENTS]
    fig.legend(handles=handles, loc="upper center", ncol=len(SEGMENTS), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.005, "Trials on analysed tasks. Public TB2 outcomes are inferred from duration and "
             "step count; ours come from Harbor's result.json.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summary", default="results/a9_summary.csv")
    ap.add_argument("--out", type=Path, default=Path("figures"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    fig_outcomes(read(args.summary), args.out / "a9_outcomes.png")
    print("wrote", args.out / "a9_outcomes.png")


if __name__ == "__main__":
    main()
