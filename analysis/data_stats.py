"""E3 / Data section: print the sample-size and stratification tables as Markdown.

Reads only files in the repo (tasks/*.txt and results/e7_sanity_flags.csv), so it runs offline.

  python analysis/data_stats.py > docs/data_tables.md
"""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETS = ("nemotron", "terminalworld", "tb2")


def read_ids(path):
    return path.read_text().split() if path.exists() else []


def nemotron_category(task_id):
    tier, rest = task_id.split("__", 1)
    if rest.startswith("SWE-rebench"):
        return tier, "SWE-rebench"
    return tier, re.sub(r"_task_\d+$", "", rest)


def strata_table(ids):
    c = Counter(nemotron_category(t) for t in ids)
    cats = sorted({cat for _, cat in c})
    lines = ["| Category | easy | medium | total |", "| --- | --- | --- | --- |"]
    for cat in cats:
        e, m = c[("easy", cat)], c[("medium", cat)]
        lines.append(f"| {cat} | {e} | {m} | {e + m} |")
    e = sum(v for (t, _), v in c.items() if t == "easy")
    m = sum(v for (t, _), v in c.items() if t == "medium")
    lines.append(f"| **total** | {e} | {m} | {e + m} |")
    return "\n".join(lines)


def flags_table(flags_csv):
    counts = {s: Counter() for s in SETS}
    with open(flags_csv, newline="") as f:
        for r in csv.DictReader(f):
            for flag in r["flags"].split(";"):
                counts[r["task_set"]][flag] += 1
    flags = sorted({f for c in counts.values() for f in c})
    lines = ["| Set | " + " | ".join(flags) + " |", "| --- |" + " --- |" * len(flags)]
    for s in SETS:
        lines.append(f"| {s} | " + " | ".join(str(counts[s][f]) for f in flags) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args(argv)
    t = args.root / "tasks"
    sizes = {s: len(read_ids(t / f"{s}.txt")) for s in SETS}
    excluded = read_ids(t / "nemotron_excluded.txt")
    print("## Sample sizes\n")
    print("| Set | Sampled tasks | Pilot |\n| --- | --- | --- |")
    for s in SETS:
        print(f"| {s} | {sizes[s]} | {len(read_ids(t / f'pilot_{s}.txt'))} |")
    print(f"\nNemotron tasks excluded before sampling (missing required files): {len(excluded)}\n")
    print("## Nemotron sample by difficulty and category\n")
    print(strata_table(read_ids(t / "nemotron.txt")))
    print("\n## Nemotron exclusions by difficulty and category\n")
    print(strata_table(excluded))
    flags = args.root / "results" / "e7_sanity_flags.csv"
    if flags.exists():
        print("\n## E7 sanity flags per set (a task can have several)\n")
        print(flags_table(flags))


if __name__ == "__main__":
    main()
