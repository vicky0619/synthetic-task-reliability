import csv
import math

import pytest

from a6_items import (analyse, item_stats, low_disc_lines, main, model_sets, pearson, strata,
                      summarize)

# Five models, strong (m1) to weak (m5), on seven tasks of one set. The two anchor tasks give the
# models different rest scores.
ANCHOR = {"m1": 1.0, "m2": 1.0, "m3": 0.5, "m4": 0.0, "m5": 0.0}
RATES = {m: {"easy": 1.0, "hard": 1.0 if m in ("m1", "m2") else 0.0,
             "inverse": 1.0 - ANCHOR[m], "none": 0.0, "mid": ANCHOR[m],
             "anchor1": ANCHOR[m], "anchor2": ANCHOR[m]} for m in ANCHOR}


def by_task(items):
    return {it["task_id"]: it for it in items}


def test_pearson():
    assert pearson([0, 1, 2], [0, 2, 4]) == pytest.approx(1.0)
    assert pearson([0, 1, 2], [4, 2, 0]) == pytest.approx(-1.0)
    assert pearson([1, 1, 1], [0, 1, 2]) is None


def test_item_stats_difficulty_and_shares():
    items = by_task(item_stats(RATES))
    assert items["easy"]["p"] == 1.0 and items["easy"]["all_pass"] and items["easy"]["solved_by_all"]
    assert items["none"]["p"] == 0.0 and items["none"]["all_fail"]
    assert items["mid"]["p"] == pytest.approx(0.5)
    assert not items["mid"]["solved_by_all"]


def test_discrimination_sign_and_undefined():
    items = by_task(item_stats(RATES))
    assert items["hard"]["disc"] > 0.8 and not items["hard"]["low_disc"]
    assert items["inverse"]["disc"] < 0 and items["inverse"]["low_disc"]
    # Same rate for every model: discrimination undefined, counted as low.
    assert items["easy"]["disc"] is None and items["easy"]["low_disc"]
    # Stronger half (m1, m2) minus weaker half (m4, m5).
    assert items["hard"]["ul_diff"] == pytest.approx(1.0)


def test_rest_score_leaves_the_task_out():
    # A task that alone decides the ranking: with the task left out every model has the same
    # rest score, so its discrimination is undefined rather than a perfect 1.
    rates = {f"m{i}": {"t": float(i % 2), "a": 0.5, "b": 0.5} for i in range(5)}
    assert by_task(item_stats(rates))["t"]["disc"] is None


def test_too_few_models_gives_no_discrimination():
    rates = {m: RATES[m] for m in ("m1", "m2", "m5")}
    assert all(it["disc"] is None for it in item_stats(rates))


def test_summarize_shares_and_ci():
    s = summarize(item_stats(RATES), n_boot=200)
    assert s["n_tasks"] == 7 and s["all_pass"] == pytest.approx(1 / 7) and s["all_fail"] == pytest.approx(1 / 7)
    assert s["n_disc"] == 5 and s["neg_disc"] == pytest.approx(1 / 5)
    assert s["all_pass_lo"] <= s["all_pass"] <= s["all_pass_hi"]


def test_strata():
    assert strata("nemotron", "medium__data_querying_task_3238") == ("medium", "data_querying")
    assert strata("tb2", "medium__x_task_1") == ("", "")


def test_model_sets_common_and_all():
    rates = {(m, s): {} for m in ("a", "b") for s in ("nemotron", "terminalworld", "tb2")}
    rates[("public", "tb2")] = {}
    sets = model_sets(rates)
    assert sets["common"]["tb2"] == ["a", "b"]
    assert sets["all"] == {"tb2": ["a", "b", "public"]}


def test_analyse_and_low_list():
    ids = {name: f"easy__cat_task_{i}" for i, name in enumerate(sorted(RATES["m1"]))}
    rates = {(m, "nemotron"): {ids[t]: v for t, v in r.items()} for m, r in RATES.items()}
    items, summary = analyse(rates, n_boot=50)
    assert {r["stratum"] for r in summary} == {"all", "difficulty=easy", "category=cat"}
    lines = low_disc_lines(items)
    assert f"nemotron/{ids['none']}  # all models fail" in lines
    assert any(l.startswith(f"nemotron/{ids['inverse']}  # disc -") for l in lines)


def test_main_end_to_end(tmp_path):
    res = tmp_path / "r.csv"
    with res.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "task_set", "task_id", "trial", "pass"])
        for m, r in RATES.items():
            for t, v in r.items():
                # Two trials whose mean is the rate (0.5 -> one pass, one fail).
                for trial, passed in enumerate((v >= 0.5, v == 1.0), 1):
                    w.writerow([m, "tb2", t, trial, int(passed)])
    excl = tmp_path / "x.txt"
    excl.write_text("tb2/none  # dropped\n")
    out, summ, low = tmp_path / "i.csv", tmp_path / "s.csv", tmp_path / "low.txt"
    main([str(res), "--exclude", str(excl), "--out", str(out), "--summary", str(summ),
          "--low", str(low), "--n-boot", "20"])
    rows = {r["task_id"]: r for r in csv.DictReader(out.open())}
    assert set(rows) == {"easy", "hard", "inverse", "mid", "anchor1", "anchor2"}
    assert rows["easy"]["disc"] == "" and rows["easy"]["all_pass"] == "1"
    assert not math.isnan(float(rows["hard"]["disc"]))
    assert "tb2/easy  # all models pass" in low.read_text()
