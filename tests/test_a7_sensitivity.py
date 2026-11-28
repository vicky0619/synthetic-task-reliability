import csv

import pytest

import a7_sensitivity as a7

COLS = ["model", "task_set", "task_id", "trial", "pass", "tokens_in", "tokens_out", "wall_time", "cost"]
LEVEL = {"m1": 0.9, "m2": 0.6, "m3": 0.3, "m4": 0.0}  # the same rate on every good task
REVERSE = {"m1": 0.0, "m2": 0.3, "m3": 0.6, "m4": 0.9}  # a task that ranks the models backwards


def setup(n_good=40, n_bad=10):
    """Nemotron: good tasks in TB2's order plus 'bad' tasks in reverse; TB2: 8 good tasks."""
    good = [f"g{i}" for i in range(n_good)]
    bad = [f"b{i}" for i in range(n_bad)]
    tb2 = [f"t{i}" for i in range(8)]
    rates = {}
    for m in LEVEL:
        rates[(m, "nemotron")] = {t: LEVEL[m] for t in good} | {t: REVERSE[m] for t in bad}
        rates[(m, "tb2")] = {t: LEVEL[m] for t in tb2}
    return rates, {"nemotron": good + bad, "tb2": tb2}, set(bad)


def test_parse_lists():
    assert a7.parse_lists(["a8=results/a8_flagged.txt"]) == [("a8", a7.Path("results/a8_flagged.txt"), "")]
    assert a7.parse_lists(["a6=x.txt@disc"]) == [("a6", a7.Path("x.txt"), "disc")]
    with pytest.raises(SystemExit):
        a7.parse_lists(["results/a8_flagged.txt"])


def test_read_list_keeps_only_lines_whose_comment_starts_with_the_prefix(tmp_path):
    f = tmp_path / "l.txt"
    f.write_text("# header\nnemotron/a  # all models fail\nnemotron/b  # disc 0.12\ntb2/c  # disc -0.30\n")
    assert a7.read_list(f) == {("nemotron", "a"), ("nemotron", "b"), ("tb2", "c")}
    assert a7.read_list(f, "disc") == {("nemotron", "b"), ("tb2", "c")}


def test_dropping_the_bad_tasks_beats_dropping_random_ones():
    rates, tasks, bad = setup()
    r = a7.sensitivity(rates, sorted(LEVEL), tasks, "bad", bad, "nemotron", n_rep=200, seed=1)
    assert (r["n_dropped"], r["n_kept"], r["n_eq"]) == (10, 40, "4/4")
    assert r["tau_eq"] == pytest.approx(1)
    assert r["share_better"] > 0.5


def test_dropping_random_tasks_does_no_better_than_random():
    rates, tasks, _ = setup(n_good=40, n_bad=0)
    r = a7.sensitivity(rates, sorted(LEVEL), tasks, "some", {"g0", "g1", "g2"}, "nemotron", n_rep=200, seed=1)
    assert r["tau_full"] == pytest.approx(1) and r["p_full"] == 1
    assert r["share_better"] == pytest.approx(0.5)  # every round ties


def test_too_few_tasks_left_stops():
    rates, tasks, _ = setup(n_good=3, n_bad=0)
    with pytest.raises(SystemExit):
        a7.sensitivity(rates, sorted(LEVEL), tasks, "x", {"g0"}, "nemotron", n_rep=5)


def test_main_writes_a_row_per_set_and_list(tmp_path):
    rows = []
    for ts, n in (("tb2", 8), ("terminalworld", 12), ("nemotron", 12)):
        for m, k in {"m1": 3, "m2": 2, "m3": 1, "m4": 0}.items():
            rows += [(m, ts, f"{ts[0]}{i}", 1, int(i % 4 < k)) for i in range(n)]
    with (tmp_path / "r.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for model, ts, task, trial, p in rows:
            w.writerow({"model": model, "task_set": ts, "task_id": task, "trial": trial, "pass": p})
    (tmp_path / "list.txt").write_text("# test\nnemotron/n0  # bad\nnemotron/n1\n")
    out = a7.main([str(tmp_path / "r.csv"), "--out", str(tmp_path / "a7.csv"), "--n-rep", "20",
                   "--list", f"x={tmp_path / 'list.txt'}"])
    assert [(r["task_set"], r["list"]) for r in out] == [("nemotron", "none"), ("nemotron", "x"),
                                                        ("terminalworld", "none")]
    assert out[1]["n_dropped"] == 2
    with (tmp_path / "a7.csv").open() as f:
        assert next(csv.reader(f)) == a7.COLUMNS
