"""Figures and Markdown tables for A4 (synthetic-training inflation) and A5 (generator self-preference).

Reads the CSVs written by a4_inflation.py and a5_self_preference.py; writes PNGs to figures/ and the
report tables to results/a4_a5_tables.md.

Reproduce everything (from analysis/):
  R=../results; EX="--exclude ../tasks/exclude_analysis.txt"; X="$EX --exclude ../tasks/tb2_unstable.txt"
  python3 a4_inflation.py $R/e5_tb2.csv $R/e5_tb2.rerun2.csv $R/e6_*.csv \
      --out $R/a4_inflation.csv $EX --max-trials 3 --by-stratum --label main   # A4 main: all 89 TB2 tasks
  python3 a5_self_preference.py $R/e4_*.csv $R/e5_tb2.csv $R/e5_tb2.rerun2.csv $R/e6_*.csv \
      $R/tb2_public.csv --out $R/a5_self_preference.csv $X --max-trials 3
  python3 a4_a5_plots.py

--max-trials 3: public TB2 has 5 trials per task and our runs 3; capping keeps every model on the same
trial budget. Nemotron E4/E6 runs have 1 trial per task, TerminalWorld 2.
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
MODEL_LABEL = {"deepseek-v3.2": "DeepSeek-V3.2", "gpt-oss-120b": "gpt-oss-120b", "gpt-oss-20b": "gpt-oss-20b",
               "qwen3-8b": "Qwen3-8B", "qwen3.5-9b": "Qwen3.5-9B", "nemotron-terminal-8b": "Nemotron-Terminal-8B"}

# Reference categorical palette (dataviz skill, slots 1-2) plus neutral inks for print.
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


# ----------------------------------------------------------------------------------------------- A4
def a4_gain_by_set(rows, out):
    main = {r["row"]: r for r in rows if r["subset"] in ("filtered", "all", "main")}
    sets = [s for s in SET_ORDER if s in main]
    contrasts = [c for c in ("nemotron-tb2", "nemotron-terminalworld", "terminalworld-tb2") if c in main]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.15, 1]})

    # (a) dumbbell: base -> tuned pass rate per set
    for i, s in enumerate(sets):
        r = main[s]
        pb, pt = f(r["p_base"]), f(r["p_tuned"])
        ax1.plot([pb, pt], [i, i], color=MUTED, lw=2, zorder=1)
        ax1.scatter([pb], [i], s=60, color=BLUE, zorder=2, edgecolor="white", linewidth=1.5,
                    label="Qwen3-8B (base)" if i == 0 else None)
        ax1.scatter([pt], [i], s=60, color=ORANGE, zorder=2, edgecolor="white", linewidth=1.5,
                    label="Nemotron-Terminal-8B (fine-tuned)" if i == 0 else None)
        ax1.annotate(f"+{100 * f(r['gain']):.1f} pp  (n={r['n_tasks']})", (pt, i), xytext=(8, 0),
                     textcoords="offset points", va="center", fontsize=9, color=INK)
    ax1.set_yticks(range(len(sets)), [SET_LABEL[s] for s in sets])
    ax1.invert_yaxis()  # same top-to-bottom order as panel (b)
    ax1.set_xlim(0, 0.5)
    ax1.set_xlabel("Task-mean pass rate")
    ax1.set_title("(a) Pass rate before and after fine-tuning", loc="left", fontsize=10, color=INK)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2, fontsize=8.5)
    ax1.grid(axis="y", visible=False)

    # (b) gain and difference-in-differences with 95% bootstrap CIs
    items = [(SET_LABEL[s].replace("\n", " "), main[s]) for s in sets]
    items += [(c.replace("terminalworld", "TerminalWorld").replace("nemotron", "Nemotron")
               .replace("tb2", "TB2").replace("-", " − "), main[c]) for c in contrasts]
    for i, (lab, r) in enumerate(items):
        g, lo, hi = f(r["gain"]), f(r["gain_lo"]), f(r["gain_hi"])
        is_contrast = i >= len(sets)
        col = INK if is_contrast else ORANGE
        ax2.errorbar(g, i, xerr=[[g - lo], [hi - g]], fmt="o", color=col, ms=6, capsize=3, lw=1.5)
    ax2.axvline(0, color=INK2, lw=1)
    ax2.axhline(len(sets) - 0.5, color=GRID, lw=1)
    ax2.set_yticks(range(len(items)), [lab for lab, _ in items])
    ax2.invert_yaxis()
    ax2.set_xlabel("Gain in pass rate (fine-tuned − base), 95% CI")
    ax2.set_title("(b) Gain per set, and gain differences", loc="left", fontsize=10, color=INK)
    ax2.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def a4_strata(rows, out):
    strata = [r for r in rows if r["subset"].startswith(("difficulty=", "category="))]
    tb2 = next(r for r in rows if r["row"] == "tb2" and r["subset"] in ("filtered", "all", "main"))
    tw = next(r for r in rows if r["row"] == "terminalworld" and r["subset"] in ("filtered", "all", "main"))
    diff = [r for r in strata if r["subset"].startswith("difficulty=")]
    cat = sorted((r for r in strata if r["subset"].startswith("category=")), key=lambda r: -f(r["gain"]))
    items = diff + cat
    fig, ax = plt.subplots(figsize=(7.4, 5))
    ax.axvspan(f(tb2["gain_lo"]), f(tb2["gain_hi"]), color=BLUE, alpha=0.12, lw=0,
               label="TB2 gain, 95% CI")
    ax.axvline(f(tb2["gain"]), color=BLUE, lw=1.5, label=f"TB2 gain (+{100 * f(tb2['gain']):.1f} pp)")
    ax.axvline(f(tw["gain"]), color=INK2, lw=1.2, ls="--",
               label=f"TerminalWorld gain (+{100 * f(tw['gain']):.1f} pp)")
    ax.axvline(0, color=INK2, lw=1)
    for i, r in enumerate(items):
        g, lo, hi = f(r["gain"]), f(r["gain_lo"]), f(r["gain_hi"])
        ax.errorbar(g, i, xerr=[[g - lo], [hi - g]], fmt="o", color=ORANGE, ms=6, capsize=3, lw=1.5)
    labels = [f"{r['subset'].split('=')[1].replace('_', ' ')}  (n={r['n_tasks']})" for r in items]
    ax.set_yticks(range(len(items)), labels)
    ax.axhline(len(diff) - 0.5, color=MUTED, lw=1)
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=3, fontsize=8.5)
    ax.set_xlabel("Gain in pass rate on Nemotron (fine-tuned − base), 95% CI")
    ax.set_title("A4: Nemotron gain by difficulty and category, against the TB2 gain",
                 loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- A5
def a5_slope(rows, generator, out):
    models = sorted({r["model"] for r in rows})
    sets = [s for s in SET_ORDER if any(r["set"] == s for r in rows)]
    p = {(r["model"], r["set"]): f(r["pass_rate"]) for r in rows}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    xs = range(len(sets))
    # Direct labels at the right end; nudge apart so close lines do not collide.
    ends = sorted(((p[(m, sets[-1])], m) for m in models))
    placed, min_gap = {}, 0.022
    for y, m in ends:
        prev = max(placed.values(), default=-1)
        placed[m] = max(y, prev + min_gap)
    for m in models:
        ys = [p[(m, s)] for s in sets]
        gen = m == generator
        ax.plot(xs, ys, color=ORANGE if gen else MUTED, lw=2.5 if gen else 1.6, zorder=3 if gen else 2,
                marker="o", ms=7 if gen else 5, markeredgecolor="white", markeredgewidth=1.2)
        ax.annotate(MODEL_LABEL.get(m, m) + (" (generator)" if gen else ""), (len(sets) - 1, placed[m]),
                    xytext=(10, 0), textcoords="offset points", va="center", fontsize=9,
                    color=INK if gen else INK2, fontweight="bold" if gen else "normal")
    ax.set_xticks(list(xs), [SET_LABEL[s] for s in sets])
    ax.set_xlim(-0.2, len(sets) - 1 + 0.2)
    ax.set_ylim(0, None)
    ax.set_ylabel("Task-mean pass rate")
    ax.set_title("A5: Pass rate by task set (shared tasks per set)", loc="left", fontsize=10, color=INK)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def a5_shift(rows, generator, out, ref="tb2"):
    comp = [s for s in SET_ORDER if s != ref and any(r["set"] == s for r in rows)]
    fig, axes = plt.subplots(1, len(comp), figsize=(4.6 * len(comp), 3.4), sharey=True, squeeze=False)
    # One model order for every panel (the y-axis is shared): sorted by the shift on the most
    # synthetic set, so the generator's row lines up across panels.
    key_set = comp[-1]
    shift = {(r["model"], r["set"]): f(r["rlo_shift"]) for r in rows if r["set"] != ref}
    order = sorted({r["model"] for r in rows}, key=lambda m: shift[(m, key_set)])
    for ax, s in zip(axes[0], comp):
        rs = {r["model"]: r for r in rows if r["set"] == s}
        for i, m in enumerate(order):
            r = rs[m]
            v, lo, hi = f(r["rlo_shift"]), f(r["rlo_shift_lo"]), f(r["rlo_shift_hi"])
            gen = m == generator
            ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o", color=ORANGE if gen else MUTED,
                        ms=7 if gen else 5, capsize=3, lw=2 if gen else 1.4, zorder=3 if gen else 2)
        ax.set_yticks(range(len(order)), [MODEL_LABEL.get(m, m) for m in order])
        ax.axvline(0, color=INK2, lw=1)
        short = SET_LABEL[s].split("\n")[0]
        ax.set_title(f"{short} vs TB2", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Shift in relative log-odds (95% CI)\n← better on TB2   better on " + short + " →")
        ax.grid(axis="y", visible=False)
    fig.suptitle("A5: Does the task generator gain standing on its own tasks?  (orange = DeepSeek-V3.2)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- tables
def pfmt(x):
    return "<0.001" if f(x) < 0.001 else f"{f(x):.3g}"


def pct(x):
    return f"{100 * f(x):.1f}"


def tables(a4, a5, generator):
    out = ["# A4 and A5 tables", "",
           "Generated by `analysis/a4_a5_plots.py` from `results/a4_inflation.csv` and "
           "`results/a5_self_preference.csv`. Pass rates and gains in percentage points; "
           "brackets are 95% paired bootstrap CIs over tasks.", "",
           "## Table A4. Nemotron-Terminal-8B vs its base Qwen3-8B", "",
           "| Task set | Tasks | Qwen3-8B | Nemotron-Terminal-8B | Gain [95% CI] | Normalised gain | "
           "Only tuned / only base pass | McNemar p |",
           "|---|---:|---:|---:|---|---:|---:|---:|"]
    main = {r["row"]: r for r in a4 if r["subset"] in ("filtered", "all", "main")}
    for s in ("nemotron", "terminalworld", "tb2"):
        r = main[s]
        out.append(f"| {SET_LABEL[s].split(chr(10))[0]} | {r['n_tasks']} | {pct(r['p_base'])} | "
                   f"{pct(r['p_tuned'])} | +{pct(r['gain'])} [{pct(r['gain_lo'])}, {pct(r['gain_hi'])}] | "
                   f"{f(r['norm_gain']):.2f} | {r['only_tuned']} / {r['only_base']} | {pfmt(r['mcnemar_p'])} |")
    out += ["", "Difference in gains (difference in differences):", "",
            "| Contrast | Gain difference [95% CI] |", "|---|---|"]
    for c in ("nemotron-tb2", "nemotron-terminalworld", "terminalworld-tb2"):
        r = main[c]
        out.append(f"| {c.replace('-', ' − ')} | {pct(r['gain'])} [{pct(r['gain_lo'])}, {pct(r['gain_hi'])}] |")

    out += ["", "## Table A5. Pass rate (rank) per set, and the shift relative to TB2", "",
            "Relative log-odds shift = (model's logit pass rate minus the mean over models) on the set, "
            "minus the same on TB2. Positive = the model stands relatively higher on that set than on TB2.", ""]
    models = sorted({r["model"] for r in a5}, key=lambda m: (m != generator, m))
    sets = [s for s in ("tb2", "terminalworld", "nemotron") if any(r["set"] == s for r in a5)]
    idx = {(r["model"], r["set"]): r for r in a5}
    n = {s: next(r["n_tasks"] for r in a5 if r["set"] == s) for s in sets}
    head = "| Model | " + " | ".join(f"{SET_LABEL[s].split(chr(10))[0]} (n={n[s]})" for s in sets) + \
           " | Shift: TerminalWorld vs TB2 | Shift: Nemotron vs TB2 |"
    out += [head, "|---|" + "---:|" * len(sets) + "---|---|"]
    for m in models:
        cells = [f"{pct(idx[(m, s)]['pass_rate'])} ({f(idx[(m, s)]['rank']):g})" for s in sets]
        shifts = []
        for s in ("terminalworld", "nemotron"):
            r = idx[(m, s)]
            shifts.append(f"{f(r['rlo_shift']):+.2f} [{f(r['rlo_shift_lo']):+.2f}, {f(r['rlo_shift_hi']):+.2f}]")
        name = MODEL_LABEL.get(m, m) + (" **(generator)**" if m == generator else "")
        out.append(f"| {name} | " + " | ".join(cells + shifts) + " |")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a4", type=Path, default=ROOT / "results/a4_inflation.csv")
    ap.add_argument("--a5", type=Path, default=ROOT / "results/a5_self_preference.csv")
    ap.add_argument("--figures", type=Path, default=ROOT / "figures")
    ap.add_argument("--tables", type=Path, default=ROOT / "results/a4_a5_tables.md")
    ap.add_argument("--generator", default="deepseek-v3.2")
    args = ap.parse_args(argv)
    args.figures.mkdir(parents=True, exist_ok=True)
    a4, a5 = read(args.a4), read(args.a5)
    a4_gain_by_set(a4, args.figures / "a4_gain_by_set.png")
    a4_strata(a4, args.figures / "a4_nemotron_strata.png")
    a5_slope(a5, args.generator, args.figures / "a5_pass_rate_by_set.png")
    a5_shift(a5, args.generator, args.figures / "a5_shift_vs_tb2.png")
    args.tables.write_text(tables(a4, a5, args.generator))
    print(f"wrote 4 figures to {args.figures} and {args.tables}")


if __name__ == "__main__":
    main()
