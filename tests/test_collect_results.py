import json
from datetime import datetime, timedelta

from collect_results import collect_job


def write_trial(job_dir, trial_name, task="x", reward=None, rewards=None, tokens=(None, None),
                cost=None, seconds=10, start="2026-11-05T10:00:00Z", exception=None, task_path=None):
    """Create job_dir/<trial_name>/result.json shaped like Harbor's TrialResult."""
    started = datetime.fromisoformat(start.replace("Z", "+00:00"))
    if rewards is None and reward is not None:
        rewards = {"reward": reward}
    result = {
        "task_name": task,
        "started_at": started.isoformat(),
        "finished_at": (started + timedelta(seconds=seconds)).isoformat(),
        "agent_result": {"n_input_tokens": tokens[0], "n_output_tokens": tokens[1], "cost_usd": cost},
        "verifier_result": {"rewards": rewards} if rewards is not None else None,
        "exception_info": {"exception_type": exception} if exception else None,
    }
    if task_path is not None:
        result["config"] = {"task": {"path": task_path}}
    d = job_dir / trial_name
    d.mkdir()
    (d / "result.json").write_text(json.dumps(result))


def job(tmp_path):
    d = tmp_path / "nemotron__qwen3-8b__pilot"
    d.mkdir()
    return d


def test_passing_trial_becomes_a_full_row(tmp_path):
    d = job(tmp_path)
    write_trial(d, "t1__a", task="easy__x", reward=1, tokens=(100, 20), cost=0.5, seconds=30)
    rows, errors, unfinished = collect_job(d)
    assert rows == [{"model": "qwen3-8b", "task_set": "nemotron", "task_id": "easy__x", "trial": 1,
                     "pass": 1, "tokens_in": 100, "tokens_out": 20, "wall_time": 30.0, "cost": 0.5}]
    assert errors == [] and unfinished == 0


def test_failing_trial_passes_zero(tmp_path):
    d = job(tmp_path)
    write_trial(d, "t1__a", task="x", reward=0)
    assert collect_job(d)[0][0]["pass"] == 0


def test_infrastructure_failure_goes_to_errors_not_rows(tmp_path):
    d = job(tmp_path)
    write_trial(d, "t1__a", task="x", reward=None, exception="EnvironmentStartTimeoutError")
    rows, errors, _ = collect_job(d)
    assert rows == []
    assert errors == [{"model": "qwen3-8b", "task_set": "nemotron", "task_id": "x",
                       "exception_type": "EnvironmentStartTimeoutError"}]


def test_agent_timeout_with_a_verifier_result_is_a_real_result(tmp_path):
    d = job(tmp_path)
    write_trial(d, "t1__a", task="x", reward=0, exception="AgentTimeoutError")
    rows, errors, _ = collect_job(d)
    assert rows[0]["pass"] == 0 and errors == []


def test_reward_json_without_reward_key_is_an_error(tmp_path):
    d = job(tmp_path)
    write_trial(d, "t1__a", task="x", rewards={"accuracy": 1.0})
    rows, errors, _ = collect_job(d)
    assert rows == [] and len(errors) == 1
    assert errors[0]["exception_type"] == "NoReward"


def test_interrupted_trial_is_counted_and_job_result_is_ignored(tmp_path):
    d = job(tmp_path)
    (d / "result.json").write_text("{}")   # job-level file
    (d / "t2__b").mkdir()                  # no result.json yet
    (d / "t3__c").mkdir()                  # empty result.json
    (d / "t3__c" / "result.json").write_text("")
    write_trial(d, "t1__a", task="x", reward=1)
    rows, errors, unfinished = collect_job(d)
    assert len(rows) == 1 and errors == [] and unfinished == 2


def test_trials_are_numbered_by_start_time_per_task(tmp_path):
    d = job(tmp_path)
    write_trial(d, "z", task="x", reward=0, start="2026-11-05T10:00:00Z")
    write_trial(d, "a", task="x", reward=1, start="2026-11-05T11:00:00Z")
    rows = sorted(collect_job(d)[0], key=lambda r: r["trial"])
    assert [(r["trial"], r["pass"]) for r in rows] == [(1, 0), (2, 1)]


def test_missing_tokens_and_cost_stay_blank_not_zero(tmp_path):
    d = job(tmp_path)
    write_trial(d, "t", task="x", reward=0, tokens=(None, None), cost=None)
    row = collect_job(d)[0][0]
    assert row["tokens_in"] is None and row["tokens_out"] is None and row["cost"] is None


def test_task_id_is_basename_of_config_task_path_not_task_name(tmp_path):
    d = job(tmp_path)
    write_trial(d, "t1__a", task="terminalworld/522753", reward=0,
                task_path="data/tasks/terminalworld/tw_522753")
    write_trial(d, "t2__a", task="terminalworld/522753", reward=None, exception="RuntimeError",
                task_path="data/tasks/terminalworld/tw_522753", start="2026-11-05T11:00:00Z")
    rows, errors, _ = collect_job(d)
    assert rows[0]["task_id"] == "tw_522753" and errors[0]["task_id"] == "tw_522753"


def test_task_id_falls_back_to_task_name_without_a_task_path(tmp_path):
    d = job(tmp_path)
    write_trial(d, "t1__a", task="cancel-async-tasks", reward=0)
    assert collect_job(d)[0][0]["task_id"] == "cancel-async-tasks"


def test_job_environment_reads_the_saved_provider(tmp_path):
    from collect_results import job_environment
    d = tmp_path / "tb2__m__full"
    d.mkdir()
    assert job_environment(d) is None
    (d / "config.json").write_text(json.dumps({"environment": {"type": "sail"}}))
    assert job_environment(d) == "sail"
