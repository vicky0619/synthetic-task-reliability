import csv

import pytest

import a3_spectrum as a3

COLS = ["model", "task_set", "task_id", "trial", "pass", "tokens_in", "tokens_out", "wall_time", "cost"]
GOOD = {"m1": 3, "m2": 2, "m3": 1, "m4": 0}  # tasks passed out of 4 per block, same order everywhere


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for model, ts, task, trial, p in rows:
            w.writerow({"model": model, "task_set": ts, "task_id": task, "trial": trial, "pass": p})
    return path


def rates_for(task_ids, order=GOOD, task_set="nemotron"):
    """Every model passes the first `order[m]` tasks of each block of 4: ranks agree everywhere."""
    return {(m, task_set): {t: float(i % 4 < k) for i, t in enumerate(task_ids)} for m, k in order.items()}


# ---------- task ids ----------

def test_difficulty_and_category_from_task_id():
    assert a3.difficulty("easy__data_processing_task_0029") == "easy"
    assert a3.category("easy__data_processing_task_0029") == "data_processing"
    assert a3.category("medium__scientific_computing_task_4802") == "scientific_computing"


# ---------- spectrum ----------

def test_spectrum_cuts_every_set_to_half_of_tb2_and_pairs_the_differences():
    tasks = {"tb2": [f"b{i}" for i in range(8)], "nemotron": [f"n{i}" for i in range(16)],
             "terminalworld": [f"w{i}" for i in range(12)]}
    level = {"m1": 0.9, "m2": 0.6, "m3": 0.3, "m4": 0.0}  # the same rate on every task: any subset agrees
    rates = {(m, s): {t: v for t in ts} for s, ts in tasks.items() for m, v in level.items()}
    rows = {r["row"]: r for r in a3.spectrum(rates, sorted(GOOD), tasks, n_rep=30, seed=1)}
    assert list(rows) == ["nemotron", "terminalworld", "ceiling", "nemotron-ceiling", "terminalworld-ceiling",
                          "terminalworld-nemotron"]
    assert all(r["n_tasks"] == "4/4" for r in rows.values())
    assert rows["ceiling"]["tau"] == pytest.approx(1) and rows["nemotron"]["tau"] == pytest.approx(1)
    assert rows["nemotron-ceiling"]["tau"] == pytest.approx(0)
    assert rows["nemotron-ceiling"]["share_gt0"] == 0


# ---------- subsets ----------

def test_subsets_flags_a_category_that_reverses_the_order():
    good = [f"easy__a_task_{i}" for i in range(8)] + [f"easy__b_task_{i}" for i in range(8)]
    bad = [f"medium__c_task_{i}" for i in range(8)]
    rates = rates_for(good)
    reverse = {"m1": 0, "m2": 1, "m3": 2, "m4": 3}
    for m, k in reverse.items():
        rates[(m, "nemotron")] |= {t: float(i % 4 < k) for i, t in enumerate(bad)}
    rates |= rates_for([f"b{i}" for i in range(4)], task_set="tb2")
    tasks = {"nemotron": good + bad, "tb2": [f"b{i}" for i in range(4)]}
    rows = {r["subset"]: r for r in a3.subsets(rates, sorted(GOOD), tasks, n_rep=200, seed=1)}
    assert [r["group"] for r in rows.values()] == ["difficulty", "difficulty", "category", "category", "category"]
    assert rows["c"]["tau"] == pytest.approx(-1) and rows["c"]["n_tasks"] == "8/4"
    assert rows["a"]["tau"] == pytest.approx(1)
    assert rows["c"]["p_low"] < 0.05 < rows["a"]["p_low"]


# ---------- end to end ----------

def test_main_writes_both_csvs(tmp_path):
    rows = []
    for ts, ids in (("tb2", [f"b{i}" for i in range(8)]), ("terminalworld", [f"w{i}" for i in range(8)]),
                    ("nemotron", [f"easy__x_task_{i}" for i in range(8)] + [f"medium__y_task_{i}" for i in range(8)])):
        for m, k in GOOD.items():
            rows += [(m, ts, t, 1, int(i % 4 < k)) for i, t in enumerate(ids)]
    a3.main([str(write_csv(tmp_path / "r.csv", rows)), "--out", str(tmp_path / "s.csv"),
             "--subsets", str(tmp_path / "sub.csv"), "--n-rep", "20"])
    for name, cols in (("s.csv", a3.SPECTRUM_COLUMNS), ("sub.csv", a3.SUBSET_COLUMNS)):
        with (tmp_path / name).open() as f:
            assert next(csv.reader(f)) == cols
