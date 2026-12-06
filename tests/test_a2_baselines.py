import csv

import pytest

import a2_baselines as a2

COLS = ["model", "task_set", "task_id", "trial", "pass", "tokens_in", "tokens_out", "wall_time", "cost"]
A = {"m1": 0.5, "m2": 0.3, "m3": 0.1}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for model, ts, task, trial, p in rows:
            w.writerow({"model": model, "task_set": ts, "task_id": task, "trial": trial, "pass": p})
    return path


# ---------- floor ----------

def test_permutation_floor_enumerates_every_ordering_and_is_symmetric():
    perm = a2.permutation_taus(A)
    assert len(perm) == 6  # 3! orderings
    assert sum(perm) == pytest.approx(0)
    assert perm == sorted(perm) and perm[0] == -1 and perm[-1] == 1


def test_p_perm_is_one_ordering_for_perfect_agreement_without_ties():
    perm = a2.permutation_taus(A)
    assert a2.p_perm(1.0, perm) == pytest.approx(1 / 6)
    assert a2.p_perm(-1.0, perm) == 1


def test_p_perm_counts_both_orderings_of_a_tied_pair():
    # m2 and m3 tie in the reference: two orderings reach the top tau.
    perm = a2.permutation_taus({"m1": 0.5, "m2": 0.2, "m3": 0.2})
    assert a2.p_perm(perm[-1], perm) == pytest.approx(2 / 6)


# ---------- ceiling ----------

def test_split_half_is_one_when_every_task_ranks_the_models_the_same():
    tasks = [f"t{i}" for i in range(10)]
    rates = {(m, "tb2"): {t: s for t in tasks} for m, s in A.items()}
    taus = a2.split_half_taus(rates, sorted(A), "tb2", tasks, n_split=50, seed=1)
    assert len(taus) == 50 and set(taus) == {1}


def test_split_half_skips_splits_where_a_half_ties_every_model():
    rates = {(m, "tb2"): {"t0": 0.0, "t1": 0.0} for m in A}
    assert a2.split_half_taus(rates, sorted(A), "tb2", ["t0", "t1"], n_split=5) == []


# ---------- end to end ----------

def test_main_writes_floor_proxy_sets_and_ceiling(tmp_path):
    good = {"m1": 3, "m2": 2, "m3": 1, "m4": 0}  # tasks passed out of 4, same order everywhere
    rows = []
    for ts in ("nemotron", "terminalworld", "tb2"):
        for m, k in good.items():
            rows += [(m, ts, f"{ts}{i}", 1, int(i < k)) for i in range(4)]
    for m, k in {"m1": 0, "m2": 1, "m3": 2, "m4": 3}.items():  # proxy: the reverse order
        rows += [(m, "e8", f"p{i}", 1, int(i < k)) for i in range(4)]
    out = a2.main([str(write_csv(tmp_path / "r.csv", rows)), "--out", str(tmp_path / "a2.csv"),
                   "--n-boot", "50", "--n-split", "50"])
    by = {r["baseline"] + ":" + r["pair"]: r for r in out}
    assert list(by) == ["floor:random-tb2", "proxy:e8-tb2", "set:nemotron-tb2", "set:terminalworld-tb2",
                        "ceiling:tb2half-tb2half"]
    assert by["proxy:e8-tb2"]["tau"] == pytest.approx(-1)
    assert by["proxy:e8-tb2"]["p_perm"] == 1
    assert by["set:nemotron-tb2"]["tau"] == pytest.approx(1)
    assert by["set:nemotron-tb2"]["p_perm"] == pytest.approx(1 / 24)
    assert by["ceiling:tb2half-tb2half"]["n_tasks"] == "2/2"
    with (tmp_path / "a2.csv").open() as f:
        assert next(csv.reader(f)) == a2.COLUMNS
