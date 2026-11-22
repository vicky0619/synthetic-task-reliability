import csv
import math

import pytest

import a1_rank_agreement as a1

COLS = ["model", "task_set", "task_id", "trial", "pass", "tokens_in", "tokens_out", "wall_time", "cost"]
A = {"m1": 0.5, "m2": 0.3, "m3": 0.1}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for model, ts, task, trial, p in rows:
            w.writerow({"model": model, "task_set": ts, "task_id": task, "trial": trial, "pass": p})
    return path


# ---------- rank statistics ----------

def test_tau_identical_reversed_and_one_swap():
    assert a1.kendall_tau_b(A, A) == 1
    assert a1.kendall_tau_b(A, {"m1": 0.1, "m2": 0.3, "m3": 0.5}) == -1
    assert a1.kendall_tau_b(A, {"m1": 0.5, "m2": 0.1, "m3": 0.3}) == pytest.approx(1 / 3)  # (2 - 1) / 3


def test_tau_b_corrects_for_ties():
    # B ties m2 and m3: 2 agreeing pairs, 1 pair tied in B only -> 2 / sqrt(3 * 2)
    assert a1.kendall_tau_b(A, {"m1": 0.5, "m2": 0.2, "m3": 0.2}) == pytest.approx(2 / math.sqrt(6))


def test_ranks_share_ties_and_spearman():
    assert a1.ranks({"a": 0.9, "b": 0.5, "c": 0.5, "d": 0.1}) == {"a": 1, "b": 2.5, "c": 2.5, "d": 4}
    assert a1.spearman_rho(A, A) == pytest.approx(1)
    assert a1.spearman_rho(A, {"m1": 0.5, "m2": 0.1, "m3": 0.3}) == pytest.approx(0.5)


def test_swapped_names_the_pair_and_gaps():
    assert a1.swapped(A, {"m1": 0.5, "m2": 0.1, "m3": 0.3}) == "m2>m3 (+0.200 / -0.200)"
    assert a1.swapped(A, A) == ""


# ---------- task and model selection ----------

def test_common_models_and_tasks():
    rates = {("m1", "x"): {"t1": 1, "t2": 0}, ("m2", "x"): {"t2": 1, "t3": 0},
             ("m1", "y"): {"u": 1}, ("m3", "x"): {"t2": 0}}
    assert a1.common_models(rates, ["x", "y"]) == ["m1"]
    assert a1.common_tasks(rates, ["m1", "m2"], "x") == ["t2"]


def test_analyse_scores_on_shared_tasks_only():
    rates = {("m1", "x"): {"t1": 1, "t2": 1, "t3": 0, "only_m1": 1},
             ("m2", "x"): {"t1": 1, "t2": 0, "t3": 0},
             ("m3", "x"): {"t1": 0, "t2": 0, "t3": 0},
             ("m1", "y"): {"u1": 1, "u2": 1}, ("m2", "y"): {"u1": 0, "u2": 1}, ("m3", "y"): {"u1": 0, "u2": 0}}
    out, score_rows = a1.analyse(rates, sets=("x", "y"), n_boot=200, seed=1)
    x = {r["model"]: r for r in score_rows if r["task_set"] == "x"}
    assert x["m1"]["score"] == pytest.approx(2 / 3) and x["m1"]["n_tasks"] == 3  # "only_m1" left out
    assert [r["model"] for r in score_rows if r["task_set"] == "x"] == ["m1", "m2", "m3"]
    assert out[0]["pair"] == "x-y" and out[0]["tau"] == 1 and out[0]["n_tasks"] == "3/2"
    assert out[0]["tau_lo"] <= out[0]["tau"] <= out[0]["tau_hi"]


def test_analyse_needs_three_models():
    rates = {("m1", "x"): {"t": 1}, ("m1", "y"): {"t": 1}, ("m2", "x"): {"t": 0}}
    with pytest.raises(SystemExit, match="at least 3 models"):
        a1.analyse(rates, sets=("x", "y"), n_boot=5)


# ---------- main ----------

def test_main_applies_exclusions_trial_cap_and_drop_model(tmp_path):
    rows = []
    for model, p in (("m1", 1), ("m2", 0), ("m3", 0)):
        for ts in ("x", "y"):
            for t in ("t1", "t2"):
                for trial in (1, 2, 3, 4):
                    rows.append((model, ts, t, trial, 1 if (model == "m2" and trial == 4) else p))
    rows += [("m1", "x", "bad", 1, 0), ("m2", "x", "bad", 1, 1), ("m3", "x", "bad", 1, 1)]
    src = write_csv(tmp_path / "r.csv", rows)
    excl = tmp_path / "ex.txt"
    excl.write_text("x/bad  # broken\n")
    out, scores = tmp_path / "a1.csv", tmp_path / "s.csv"
    a1.main([str(src), "--exclude", str(excl), "--max-trials", "3", "--sets", "x", "y", "--n-boot", "50",
             "--out", str(out), "--scores", str(scores)])
    got = list(csv.DictReader(out.open()))
    assert got[0]["n_tasks"] == "2/2"  # "bad" excluded
    s = {(r["task_set"], r["model"]): r for r in csv.DictReader(scores.open())}
    assert s[("x", "m2")]["score"] == "0.0000"  # trial 4 (the only pass) dropped by --max-trials 3


def test_main_refuses_when_drop_leaves_too_few_models(tmp_path):
    src = write_csv(tmp_path / "r.csv", [(m, s, "t", 1, 1) for m in ("m1", "m2", "m3") for s in ("x", "y")])
    with pytest.raises(SystemExit, match="at least 3 models"):
        a1.main([str(src), "--sets", "x", "y", "--n-boot", "5", "--drop-model", "m3",
                 "--out", str(tmp_path / "o.csv")])
