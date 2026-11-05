import pytest

from estimate_budget import estimate, planned_trials

RUN = {"trials": {"tb2": 3, "terminalworld": 2, "nemotron": 1},
       "planned_tasks": {"tb2": 89, "terminalworld": 100, "nemotron": 300},
       "credit_usd": {"inference": 500, "sandbox": 500}, "sandbox_usd_per_hour": 1.0}
MODELS = {"small": {"model_name": "x", "usd_per_mtok_in": 1.0, "usd_per_mtok_out": 2.0},
          "mid": {"model_name": "y", "usd_per_mtok_in": 10.0, "usd_per_mtok_out": 20.0, "proxy": "small"},
          "nop": {"agent": "nop"}}


def row(model="small", tokens_in=1_000_000, tokens_out=500_000, wall=3600.0, passed=1):
    return dict(model=model, task_set="tb2", task_id="t", trial=1, **{"pass": passed},
                tokens_in=tokens_in, tokens_out=tokens_out, wall_time=wall, cost=None)


def test_planned_trials_matches_spec():
    assert planned_trials(RUN, "tb2") == 267
    assert planned_trials(RUN, "terminalworld") == 200
    assert planned_trials(RUN, "nemotron") == 300


def test_cost_scales_mean_tokens_by_planned_trials():
    r = next(x for x in estimate([row()], RUN, MODELS) if x["model"] == "small")
    assert r["llm_usd"] == pytest.approx(267 * (1.0 + 1.0))   # $1 in + $1 out per trial
    assert r["sandbox_usd"] == pytest.approx(267 * 1.0)


def test_unpiloted_model_uses_proxy_tokens_with_its_own_prices():
    r = next(x for x in estimate([row()], RUN, MODELS) if x["model"] == "mid")
    assert r["n_pilot"] == 0
    assert r["llm_usd"] == pytest.approx(267 * (10.0 + 10.0))


def test_rows_with_missing_tokens_are_excluded_from_means_not_counted_as_free():
    rows = [row(), row(tokens_in=None, tokens_out=None)]
    r = next(x for x in estimate(rows, RUN, MODELS) if x["model"] == "small")
    assert r["mean_tokens_in"] == 1_000_000
    assert r["n_pilot"] == 2


def test_nop_has_no_llm_cost():
    rows = [row(model="nop", tokens_in=None, tokens_out=None, passed=0)]
    r = next(x for x in estimate(rows, RUN, MODELS) if x["model"] == "nop")
    assert r["llm_usd"] == 0 and r["pass_rate"] == 0


def test_model_without_rows_or_proxy_has_no_data():
    models = {**MODELS, "lonely": {"model_name": "z", "usd_per_mtok_in": 1.0, "usd_per_mtok_out": 1.0}}
    r = next(x for x in estimate([row()], RUN, models) if x["model"] == "lonely")
    assert r["llm_usd"] is None and r["sandbox_usd"] is None
