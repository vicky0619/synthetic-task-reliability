import csv
import json

import pytest

from a9_failures import (classify, classify_public, find_jobs, load_ours, main, read_trial,
                         select_trials, summarize)


def write_trial(job_dir, trial, reward=None, exception=None, start="2026-11-17T10:00:00Z",
                end="2026-11-17T10:15:00Z", api_ms=(1000, 3000)):
    d = job_dir / trial
    d.mkdir(parents=True)
    r = {"task_name": "other/name", "started_at": start, "finished_at": end,
         "config": {"task": {"path": f"data/tasks/x/{trial.rsplit('__', 1)[0]}"}},
         "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
         "exception_info": {"exception_type": exception} if exception else None,
         "agent_result": {"metadata": {"n_episodes": len(api_ms), "api_request_times_msec": list(api_ms)}}}
    (d / "result.json").write_text(json.dumps(r))
    return d / "result.json"


@pytest.mark.parametrize("reward,exc,want", [
    (1.0, None, "pass"),
    (1.0, "AgentTimeoutError", "pass"),
    (0.0, None, "wrong_output"),
    (0.0, "AgentTimeoutError", "timeout"),
    (None, "AgentTimeoutError", "no_score_timeout"),
    (None, "ResourceExhaustedError", "no_score_infra"),
    (None, "ImageBuildError", "no_score_env"),
    (None, "SomethingNew", "unknown"),
])
def test_classify(reward, exc, want):
    assert classify(reward, exc) == want


def test_classify_public():
    assert classify_public(1, 2000, 900, 10, capped=False) == "pass"
    assert classify_public(0, 900, 900, 10, capped=False) == "timeout"
    assert classify_public(0, 500, 900, 200, capped=True) == "turn_limit"
    assert classify_public(0, 500, 900, 200, capped=False) == "wrong_output"
    assert classify_public(0, None, None, None, capped=False) == "wrong_output"


def test_read_trial_uses_task_path_and_job(tmp_path):
    p = write_trial(tmp_path / "terminalworld__m1__full", "tw_126420__abc", reward=0.0,
                    exception="AgentTimeoutError")
    t = read_trial(p, "terminalworld__m1__full")
    assert (t["model"], t["task_set"], t["task_id"]) == ("m1", "terminalworld", "tw_126420")
    # Harbor truncates long task names in the trial folder; the task path keeps the full ID.
    r = json.loads(p.read_text())
    r["config"]["task"]["path"] = "data/tasks/nemotron/easy__scientific_computing_task_4497"
    p.write_text(json.dumps(r))
    assert read_trial(p, "nemotron__m1__full")["task_id"] == "easy__scientific_computing_task_4497"
    assert t["outcome"] == "timeout" and t["duration_sec"] == 900.0
    assert t["n_steps"] == 2 and t["api_sec_mean"] == 2.0


def test_select_trials_drops_attempts_a_rerun_replaced():
    def t(task, reward, start, task_set="terminalworld"):
        return {"model": "m", "task_set": task_set, "task_id": task, "reward": reward, "started_at": start}
    trials = [
        t("a", None, "1"), t("a", 1.0, "2"), t("a", 0.0, "3"),  # 2 scored: the failed attempt is dropped
        t("b", None, "1"), t("b", None, "2"), t("b", 0.0, "3"),  # 1 scored + latest unscored
        t("c", None, "1", task_set="nemotron"), t("c", None, "2", task_set="nemotron"),  # 1 planned
    ]
    kept = select_trials(trials)
    by = {}
    for k in kept:
        by.setdefault(k["task_id"], []).append((k["reward"], k["started_at"]))
    assert sorted(by["a"]) == [(0.0, "3"), (1.0, "2")]
    assert sorted(by["b"], key=str) == [(0.0, "3"), (None, "2")]
    assert by["c"] == [(None, "2")]


def test_find_jobs_skips_checks_and_sail(tmp_path):
    for name in ("tb2__m__full", "tb2__m__full-rerun2-n1", "tb2__m__full-sail", "tb2__nop__smoke",
                 "tb2__m__e2", "e8_gen", "terminalworld__m__full-rerun-modal"):
        (tmp_path / name).mkdir()
    assert sorted(p.split("/")[-1] for p in find_jobs([str(tmp_path)])) == [
        "tb2__m__full", "tb2__m__full-rerun2-n1", "terminalworld__m__full-rerun-modal"]


def test_summarize_shares():
    rows = [{"source": "ours", "model": "m", "task_set": "tb2", "outcome": o}
            for o in ("pass", "wrong_output", "timeout", "timeout", "no_score_env")]
    s = summarize(rows)[0]
    assert s["n_trials"] == 5 and s["n_scored"] == 4 and s["n_failed"] == 3
    assert s["share_timeout"] == pytest.approx(0.4)
    assert s["fail_share_timeout"] == pytest.approx(2 / 3)


def test_main_end_to_end(tmp_path):
    job = tmp_path / "jobs" / "tb2__m__full"
    write_trial(job, "t1__a", reward=1.0)
    write_trial(job, "t2__a", reward=0.0)
    write_trial(job, "dropped__a", reward=0.0)
    excl = tmp_path / "x.txt"
    excl.write_text("tb2/dropped  # unstable\n")
    out, summ = tmp_path / "trials.csv", tmp_path / "summary.csv"
    main([str(tmp_path / "jobs"), "--exclude", str(excl), "--out", str(out), "--summary", str(summ)])
    rows = list(csv.DictReader(out.open()))
    assert {r["task_id"] for r in rows} == {"t1", "t2"}
    s = next(csv.DictReader(summ.open()))
    assert s["n_pass"] == "1" and s["n_wrong_output"] == "1"
    assert load_ours([str(tmp_path / "jobs")])  # loads without the exclusions too
