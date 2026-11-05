import pytest
from harbor.models.job.config import JobConfig

from make_job import TASK_SETS, build_job

RUN = {"environment": {"type": "modal"}, "n_concurrent_trials": 4, "retry": {"max_retries": 2},
       "agent": {"name": "terminus-2", "max_turns": 100, "override_timeout_sec": 1800},
       "trials": {"tb2": 3, "terminalworld": 2, "nemotron": 1}}
MODELS = {"nop": {"agent": "nop"},
          "m1": {"model_name": "fireworks_ai/x", "api_base": "https://h/v1",
                 "usd_per_mtok_in": 1, "usd_per_mtok_out": 2}}


def test_limits_are_identical_across_task_sets():
    jobs = [build_job("m1", s, "full", RUN, MODELS, ["t"]) for s in TASK_SETS]
    agents = [j["agents"][0] for j in jobs]
    assert all(a == agents[0] for a in agents)
    assert agents[0]["kwargs"]["max_turns"] == 100
    assert agents[0]["override_timeout_sec"] == 1800
    assert agents[0]["kwargs"]["api_base"] == "https://h/v1"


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
