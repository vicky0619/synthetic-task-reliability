import pytest

from estimate_budget import count_missing_pairs, estimate, planned_trials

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


def test_missing_pairs_counts_unpiloted_sets_and_no_data_models():
    # small and mid (via proxy) only have tb2; nop has no rows: 3 models x 3 sets - 2 done = 7
    results = estimate([row()], RUN, MODELS)
    assert count_missing_pairs(results, RUN, MODELS) == 7


def test_missing_pairs_zero_when_everything_estimated():
    run = {**RUN, "planned_tasks": {"tb2": 89}}
    rows = [row(), row(model="nop", tokens_in=None, tokens_out=None, passed=0)]
    results = estimate(rows, run, MODELS)
    assert count_missing_pairs(results, run, MODELS) == 0


def test_unknown_task_set_raises_value_error_naming_it():
    bad = {**row(), "task_set": "mystery"}
    with pytest.raises(ValueError, match="mystery"):
        estimate([bad], RUN, MODELS)


def test_missing_price_key_raises_value_error_naming_model_and_key():
    models = {"small": {"model_name": "x", "usd_per_mtok_in": 1.0}}
    with pytest.raises(ValueError, match="small.*usd_per_mtok_out"):
        estimate([row()], RUN, models)


def test_public_set_gets_no_row_even_with_proxy_rows():
    models = {**MODELS, "mid": {**MODELS["mid"], "public_sets": ["tb2"]}}
    assert not [x for x in estimate([row()], RUN, models) if x["model"] == "mid" and x["task_set"] == "tb2"]


def test_missing_pairs_ignores_public_sets():
    models = {"k": {"model_name": "x", "public_sets": ["tb2"]}}
    results = [dict(model="k", task_set=ts, llm_usd=1.0, sandbox_usd=1.0)
               for ts in ("terminalworld", "nemotron")]
    assert count_missing_pairs(results, RUN, models) == 0


def test_unknown_public_set_raises_value_error_naming_model_and_set():
    models = {"k": {"model_name": "x", "public_sets": ["tb-2"]}}
    with pytest.raises(ValueError, match="k.*tb-2"):
        estimate([row()], RUN, models)
    with pytest.raises(ValueError, match="k.*tb-2"):
        count_missing_pairs([], RUN, models)


def test_task_sets_counts_as_skipped_and_oracle_has_no_llm_cost():
    from estimate_budget import _public_sets
    run = {"planned_tasks": {"tb2": 89, "terminalworld": 100, "nemotron": 300}}
    cfg = {"agent": "oracle", "task_sets": ["tb2", "terminalworld"]}
    assert _public_sets("oracle", cfg, run) == ["nemotron"]
