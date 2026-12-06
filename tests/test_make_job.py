import pytest
from harbor.models.job.config import JobConfig

from make_job import TASK_SETS, build_job, wanted_pairs

RUN = {"environment": {"type": "modal"}, "n_concurrent_trials": 4, "retry": {"max_retries": 2},
       "agent": {"name": "terminus-2", "kwargs": {"temperature": 0.7}},
       "trials": {"tb2": 3, "terminalworld": 2, "nemotron": 1}}
MODELS = {"nop": {"agent": "nop"},
          "m1": {"model_name": "fireworks_ai/x", "api_base": "https://h/v1",
                 "usd_per_mtok_in": 1, "usd_per_mtok_out": 2}}


def test_no_turn_or_timeout_limits_are_emitted():
    babel = {"b": {"model_name": "openai/x", "api_base": "http://localhost:8001/v1",
                   "model_info": {"max_input_tokens": 32768, "max_output_tokens": 4096}}}
    for task_set in TASK_SETS:
        agent = build_job("b", task_set, "full", RUN, babel, ["t"])["agents"][0]
        assert "override_timeout_sec" not in agent and "max_turns" not in agent["kwargs"]
        assert set(agent["kwargs"]) == {"api_base", "model_info", "temperature"}
        agent = build_job("m1", task_set, "full", RUN, MODELS, ["t"])["agents"][0]
        assert "override_timeout_sec" not in agent and "max_turns" not in agent.get("kwargs", {})


def test_run_level_agent_kwargs_reach_every_llm_agent():
    # Public TB2 runs used Harbor <= 0.1.44, where Terminus-2 defaulted to temperature 0.7.
    api = {"a": {"model_name": "fireworks_ai/x"}}
    assert build_job("a", "tb2", "full", RUN, api, ["t"])["agents"][0]["kwargs"] == {"temperature": 0.7}
    no_kwargs = {**RUN, "agent": {"name": "terminus-2"}}
    assert "kwargs" not in build_job("a", "tb2", "full", no_kwargs, api, ["t"])["agents"][0]


def test_wanted_pairs_skips_public_sets():
    models = {"k": {"model_name": "x", "public_sets": ["tb2"]}, "m1": MODELS["m1"]}
    pairs = wanted_pairs(models, ["k", "m1"])
    assert ("k", "tb2") not in pairs
    assert ("k", "nemotron") in pairs and ("m1", "tb2") in pairs
    assert len(pairs) == 5


def test_self_hosted_model_passes_model_info():
    models = {"b": {"model_name": "openai/x", "api_base": "http://localhost:8001/v1",
                    "model_info": {"max_input_tokens": 32768, "max_output_tokens": 4096},
                    "usd_per_mtok_in": 0, "usd_per_mtok_out": 0}}
    kwargs = build_job("b", "tb2", "pilot", RUN, models, ["t"])["agents"][0]["kwargs"]
    assert kwargs["model_info"]["max_input_tokens"] == 32768


def test_trial_counts_follow_the_spec_on_full_and_are_one_on_pilot():
    assert build_job("m1", "tb2", "full", RUN, MODELS, ["t"])["n_attempts"] == 3
    assert build_job("m1", "terminalworld", "full", RUN, MODELS, ["t"])["n_attempts"] == 2
    assert build_job("m1", "nemotron", "full", RUN, MODELS, ["t"])["n_attempts"] == 1
    assert build_job("m1", "tb2", "pilot", RUN, MODELS, ["t"])["n_attempts"] == 1


def test_dataset_source_by_task_set():
    tb2 = build_job("m1", "tb2", "pilot", RUN, MODELS, ["a"])["datasets"][0]
    assert (tb2["name"], tb2["version"], tb2["task_names"]) == ("terminal-bench", "2.0", ["a"])
    nem = build_job("m1", "nemotron", "pilot", RUN, MODELS, ["b"])["datasets"][0]
    assert nem["path"] == "data/tasks/nemotron" and nem["task_names"] == ["b"]


def test_nop_has_no_model_or_llm_kwargs():
    agent = build_job("nop", "tb2", "pilot", RUN, MODELS, ["t"])["agents"][0]
    assert agent["name"] == "nop" and "model_name" not in agent and "kwargs" not in agent


def test_job_name_format_and_schema():
    job = build_job("m1", "nemotron", "pilot", RUN, MODELS, ["t"])
    assert job["job_name"] == "nemotron__m1__pilot"
    JobConfig.model_validate(job)


def test_alias_with_separator_is_rejected():
    with pytest.raises(ValueError):
        build_job("a__b", "tb2", "pilot", RUN, {"a__b": MODELS["m1"]}, ["t"])


def test_wanted_pairs_rejects_unknown_public_set():
    models = {"k": {"model_name": "x", "public_sets": ["tb-2"]}}
    with pytest.raises(ValueError, match="k.*tb-2"):
        wanted_pairs(models, ["k"])


def test_oracle_is_a_non_llm_agent():
    models = {"oracle": {"agent": "oracle", "task_sets": ["tb2", "terminalworld"]}}
    agent = build_job("oracle", "tb2", "sanity", RUN, models, ["t"])["agents"][0]
    assert agent == {"name": "oracle"}


def test_sanity_tier_runs_each_task_once():
    for task_set in TASK_SETS:
        job = build_job("nop", task_set, "sanity", RUN, MODELS, ["t"])
        assert job["n_attempts"] == 1 and job["job_name"] == f"{task_set}__nop__sanity"
        JobConfig.model_validate(job)


def test_task_sets_limits_where_a_model_runs():
    models = {"oracle": {"agent": "oracle", "task_sets": ["tb2", "terminalworld"]}, "nop": {"agent": "nop"}}
    pairs = wanted_pairs(models, ["oracle", "nop"])
    assert ("oracle", "nemotron") not in pairs
    assert ("oracle", "tb2") in pairs and ("nop", "nemotron") in pairs
    assert len(pairs) == 5


def test_task_sets_rejects_unknown_set():
    with pytest.raises(ValueError, match="o.*tw.*task_sets"):
        wanted_pairs({"o": {"agent": "oracle", "task_sets": ["tw"]}}, ["o"])


def test_unknown_tier_is_rejected():
    with pytest.raises(ValueError):
        build_job("nop", "tb2", "smoke", RUN, MODELS, ["t"])


def test_attempts_overrides_the_tier_trial_count():
    assert build_job("m1", "tb2", "full", RUN, MODELS, ["t"], attempts=1)["n_attempts"] == 1
    assert build_job("m1", "tb2", "full", RUN, MODELS, ["t"], "-rerun1", 2)["n_attempts"] == 2
