import csv
import json

from e7_flags import build_rows, exception_stage, load_trials, main, task_flags, trial_outcome

T0 = "2026-11-16T10:00:00+00:00"
T1 = "2026-11-16T10:01:00+00:00"


def result(task="t1", reward=None, exception=None, message="boom\nmore", phases=("environment",)):
    """A result.json dict shaped like Harbor's TrialResult; `phases` lists the phases that started."""
    keys = {"environment": "environment_setup", "agent_setup": "agent_setup",
            "agent": "agent_execution", "verifier": "verifier"}
    d = {"task_name": task, "config": {"task": {"path": f"data/tasks/x/{task}"}},
         "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
         "exception_info": ({"exception_type": exception, "exception_message": message}
                            if exception else None)}
    for p in phases:
        d[keys[p]] = {"started_at": T0, "finished_at": T1}
    return d


ALL = ("environment", "agent_setup", "agent", "verifier")


def write_job(root, name, results):
    job = root / name
    job.mkdir()
    for i, d in enumerate(results):
        (job / f"trial{i}").mkdir()
        (job / f"trial{i}" / "result.json").write_text(json.dumps(d))
    return job


def test_stage_is_the_last_phase_that_started():
    assert exception_stage(result(phases=("environment",))) == "environment"
    assert exception_stage(result(phases=ALL)) == "verifier"


def test_stage_uses_exception_time_when_present():
    # After an agent timeout the verifier still runs, so the last phase is not the culprit.
    d = result(reward=0.0, exception="AgentTimeoutError", phases=("environment",))
    d["agent_execution"] = {"started_at": "2026-11-16T10:01:00+00:00", "finished_at": "2026-11-16T10:21:00+00:00"}
    d["verifier"] = {"started_at": "2026-11-16T10:21:01+00:00", "finished_at": "2026-11-16T10:22:00+00:00"}
    d["exception_info"]["occurred_at"] = "2026-11-16T10:20:59+00:00"
    assert exception_stage(d) == "agent"


def test_trial_outcomes():
    assert trial_outcome(result(reward=1.0, phases=ALL)) == "pass"
    assert trial_outcome(result(reward=0.0, phases=ALL)) == "fail"
    assert trial_outcome(result(exception="RuntimeError")) == "build_fail"
    assert trial_outcome(result(exception="RewardFileNotFoundError", phases=ALL)) == "verifier_error"
    # Agent timeouts count as timeouts even when the verifier still wrote a reward.
    assert trial_outcome(result(reward=0.0, exception="AgentTimeoutError", phases=ALL)) == "timeout"
    assert trial_outcome(result(exception="ValueError", phases=("environment", "agent_setup"))) == "error"


def test_task_flags():
    assert task_flags("fail", "pass") == ["ok"]
    assert task_flags("fail", None) == ["unverified"]
    assert task_flags("pass", "pass") == ["noop_pass"]
    assert task_flags("fail", "fail") == ["oracle_fail"]
    assert task_flags("build_fail", "build_fail") == ["build_fail"]
    assert task_flags("verifier_error", None) == ["verifier_broken"]
    assert task_flags(None, "pass") == ["missing_nop"]


def test_best_attempt_counts_across_reruns(tmp_path):
    write_job(tmp_path, "tb2__nop__sanity", [result(reward=0.0, phases=ALL)])
    write_job(tmp_path, "tb2__oracle__sanity", [result(reward=0.0, phases=ALL)])
    write_job(tmp_path, "tb2__oracle__sanity-rerun", [result(reward=1.0, phases=ALL)])
    rows = build_rows(load_trials(sorted(tmp_path.iterdir())))
    assert len(rows) == 1
    assert rows[0]["flags"] == "ok" and rows[0]["n_oracle"] == 2 and rows[0]["build_seconds"] == 60.0


def test_main_writes_flags_and_rerun_list(tmp_path):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    write_job(jobs, "terminalworld__nop__sanity",
              [result("a", reward=0.0, phases=ALL), result("b", exception="RuntimeError")])
    write_job(jobs, "terminalworld__oracle__sanity",
              [result("a", reward=0.0, phases=ALL), result("b", exception="RuntimeError")])
    write_job(jobs, "nemotron__nop__sanity", [result("c", reward=0.0, phases=ALL)])
    out, rerun = tmp_path / "flags.csv", tmp_path / "rerun.txt"
    main([str(p) for p in sorted(jobs.iterdir())] + ["--out", str(out), "--rerun-out", str(rerun)])
    rows = {r["task_id"]: r for r in csv.DictReader(out.open())}
    assert rows["a"]["flags"] == "oracle_fail"
    assert rows["b"]["flags"] == "build_fail"
    assert rows["b"]["nop_exception"] == "RuntimeError@environment: boom"
    assert rows["c"]["flags"] == "unverified" and rows["c"]["oracle_outcome"] == ""
    assert rerun.read_text() == "terminalworld a\n"
