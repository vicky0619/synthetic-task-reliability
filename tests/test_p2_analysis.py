import csv

import pytest

import a4_inflation as a4
import a5_self_preference as a5
from load_results import dedupe, load_exclusions, load_rows, task_pass_rates

COLS = ["model", "task_set", "task_id", "trial", "pass", "tokens_in", "tokens_out", "wall_time", "cost"]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for model, ts, task, trial, p in rows:
            w.writerow({"model": model, "task_set": ts, "task_id": task, "trial": trial, "pass": p})
    return path


# ---------- load_results ----------

def test_load_rows_skips_error_files_and_other_csvs(tmp_path):
    write_csv(tmp_path / "a.csv", [("m", "tb2", "t1", 1, 1)])
    (tmp_path / "a.errors.csv").write_text("model,task_set,task_id,exception_type\nm,tb2,t2,X\n")
    (tmp_path / "flags.csv").write_text("task_set,task_id,flags\ntb2,t1,ok\n")
    rows = load_rows([tmp_path])
    assert [(r["task_id"], r["pass"]) for r in rows] == [("t1", 1)]


def test_dedupe_renumbers_rerun_trials_instead_of_overwriting(tmp_path):
    a = write_csv(tmp_path / "a.csv", [("m", "tb2", "t1", 1, 0)])
    b = write_csv(tmp_path / "b.csv", [("m", "tb2", "t1", 1, 1)])
    rows = dedupe(load_rows([a, b]))
    assert sorted((r["trial"], r["pass"]) for r in rows) == [(1, 0), (2, 1)]
    assert task_pass_rates(rows)[("m", "tb2")]["t1"] == 0.5
    assert task_pass_rates(rows, max_trials=1)[("m", "tb2")]["t1"] == 0.0


def test_load_exclusions_uses_bad_flags_only(tmp_path):
    p = tmp_path / "f.csv"
    p.write_text("task_set,task_id,flags\nnemotron,a,unverified\nnemotron,b,verifier_broken\n"
                 "tb2,c,ok\ntb2,d,oracle_fail;noop_pass\n")
    assert load_exclusions(p) == {("nemotron", "b"), ("tb2", "d")}


# ---------- A4 ----------

def pair_rates(spec):
    """spec: {set: [(base, tuned), ...]} -> rates dict keyed like task_pass_rates."""
    rates = {}
    for s, pairs in spec.items():
        rates[(a4.BASE, s)] = {f"t{i}": b for i, (b, _) in enumerate(pairs)}
        rates[(a4.TUNED, s)] = {f"t{i}": t for i, (_, t) in enumerate(pairs)}
    return rates


def test_a4_gain_and_contrast_point_estimates():
    rates = pair_rates({"nemotron": [(0, 1), (0, 1), (0, 0), (1, 1)],   # 0.25 -> 0.75
                        "tb2": [(0, 0), (0, 1), (0, 0), (0, 0)]})       # 0.00 -> 0.25
    out = {r["row"]: r for r in a4.analyse(rates, n_boot=200)}
    assert out["nemotron"]["gain"] == pytest.approx(0.5)
    assert out["nemotron"]["norm_gain"] == pytest.approx(0.5 / 0.75)
    assert out["tb2"]["gain"] == pytest.approx(0.25)
    assert out["nemotron-tb2"]["gain"] == pytest.approx(0.25)
    assert out["nemotron"]["only_tuned"] == 2 and out["nemotron"]["only_base"] == 0
    assert "terminalworld" not in out and "nemotron-terminalworld" not in out


def test_a4_ci_is_zero_width_without_variance():
    rates = pair_rates({"nemotron": [(0, 1)] * 5, "tb2": [(0, 0)] * 5})
    out = {r["row"]: r for r in a4.analyse(rates, n_boot=100)}
    assert out["nemotron"]["gain_lo"] == out["nemotron"]["gain_hi"] == pytest.approx(1.0)
    assert out["nemotron-tb2"]["gain_lo"] == pytest.approx(1.0)


def test_a4_uses_only_tasks_both_models_have():
    rates = {(a4.BASE, "tb2"): {"a": 0, "b": 1}, (a4.TUNED, "tb2"): {"a": 1, "c": 1}}
    out = a4.analyse(rates, n_boot=10)
    assert out[0]["n_tasks"] == 1 and out[0]["gain"] == 1


def test_mcnemar_exact():
    assert a4.mcnemar([(0, 1)] * 5) == (5, 0, pytest.approx(2 / 32))
    assert a4.mcnemar([(1, 1), (0, 0)])[2] == 1.0


def test_nemotron_stratum():
    assert a4.nemotron_stratum("medium__dependency_management_task_0151") == ("medium", "dependency_management")


def test_a4_main_writes_csv(tmp_path):
    rows = []
    for s in ("nemotron", "terminalworld", "tb2"):
        for i in range(4):
            rows += [(a4.BASE, s, f"easy__security_task_{i}", 1, 0),
                     (a4.TUNED, s, f"easy__security_task_{i}", 1, int(s == "nemotron" or i == 0))]
    src = write_csv(tmp_path / "r.csv", rows)
    out = tmp_path / "a4.csv"
    a4.main([str(src), "--out", str(out), "--n-boot", "50", "--by-stratum"])
    got = {(r["row"], r["subset"]): r for r in csv.DictReader(out.open())}
    assert float(got[("nemotron-tb2", "all")]["gain"]) == pytest.approx(0.75)
    assert ("nemotron", "category=security") in got


# ---------- A5 ----------

def rates_for(table):
    """table: {(model, set): [pass per task]}"""
    return {k: {f"t{i}": v for i, v in enumerate(vals)} for k, vals in table.items()}


def test_a5_generator_shift_is_largest():
    t = {}
    # On TB2 the generator is mid-pack; on Nemotron it is clearly best.
    for m, tb2, nem in [("gen", [1, 0, 0, 0], [1, 1, 1, 0]), ("a", [1, 1, 0, 0], [1, 1, 0, 0]),
                        ("b", [0, 0, 0, 0], [0, 0, 0, 0]), ("c", [1, 1, 1, 0], [1, 1, 1, 0])]:
        t[(m, "tb2")], t[(m, "nemotron")] = tb2, nem
    rows = a5.analyse(rates_for(t), ["gen", "a", "b", "c"], ["nemotron", "tb2"], n_boot=100)
    nem = {r["model"]: r for r in rows if r["set"] == "nemotron"}
    assert nem["gen"]["shift_rank"] == 1
    assert nem["gen"]["z_shift"] > 0 and nem["c"]["z_shift"] < nem["gen"]["z_shift"]
    assert nem["gen"]["rank"] == 1.5   # tied with c on Nemotron
    assert sum(r["z_shift"] for r in nem.values()) == pytest.approx(0, abs=1e-9)


def test_a5_restricts_to_common_tasks():
    rates = {("x", "tb2"): {"a": 1, "b": 0}, ("y", "tb2"): {"a": 0}, ("z", "tb2"): {"a": 0, "c": 1}}
    assert a5.common_tasks(rates, ["x", "y", "z"], "tb2") == ["a"]


def test_a5_main_requires_generator(tmp_path):
    src = write_csv(tmp_path / "r.csv", [("a", "tb2", "t", 1, 1), ("a", "nemotron", "t", 1, 1)])
    with pytest.raises(SystemExit):
        a5.main([str(src), "--out", str(tmp_path / "o.csv"), "--sets", "nemotron,tb2"])


# ---------- exclusion lists (P3's E7 recommendations) ----------

from pathlib import Path

from load_results import exclusions, load_task_list

ROOT = Path(__file__).resolve().parent.parent


def test_load_task_list_ignores_comments(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("# header\n\ntb2/a  # why\nnemotron/easy__x_task_1\n")
    assert load_task_list(p) == {("tb2", "a"), ("nemotron", "easy__x_task_1")}
    assert exclusions([p]) == {("tb2", "a"), ("nemotron", "easy__x_task_1")}


def test_repo_exclusion_lists_match_task_lists():
    drop = load_task_list(ROOT / "tasks/exclude_analysis.txt")
    unstable = load_task_list(ROOT / "tasks/tb2_unstable.txt")
    for s, t in drop | unstable:
        assert t in (ROOT / f"tasks/{s}.txt").read_text().split(), (s, t)
    by_set = {s: sum(1 for x, _ in drop if x == s) for s in ("nemotron", "terminalworld", "tb2")}
    assert by_set == {"nemotron": 35, "terminalworld": 21, "tb2": 0}
    assert len(unstable) == 11
    rest = (ROOT / "tasks/e4_deepseek_nemotron_rest_analysed.txt").read_text().split()
    assert len(rest) == 194 and not {("nemotron", t) for t in rest} & drop


def test_a5_main_leaves_out_student_model(tmp_path):
    rows = []
    for m in ("deepseek-v3.2", "a", "b", "nemotron-terminal-8b"):
        for s in ("nemotron", "tb2"):
            for i in range(3):
                rows.append((m, s, f"t{i}", 1, int(i == 0 or (m == "deepseek-v3.2" and s == "nemotron"))))
    src = write_csv(tmp_path / "r.csv", rows)
    out = a5.main([str(src), "--out", str(tmp_path / "o.csv"), "--sets", "nemotron,tb2", "--n-boot", "20"])
    assert {r["model"] for r in out} == {"deepseek-v3.2", "a", "b"}
