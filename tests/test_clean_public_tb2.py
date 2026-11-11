import json

import pytest

from clean_public_tb2 import clean, main, model_alias, resolve_columns

# Real column names from the public dataset (checked with --inspect on 2026-11-11).
COLS = {"task_name", "agent", "model", "reward", "duration_seconds", "input_tokens",
        "output_tokens", "cache_tokens", "cost_cents", "trial_name", "trial_id",
        "started_at", "ended_at"}
TASKS = {"fix-git", "build-x"}


def row(name, model="gpt-oss-20b@together_ai", agent="terminus-2", task="fix-git",
        reward="1", tin=100, tout=20, duration=30.0, start="2025-11-01T10:00:00Z", trial_id="id",
        cost_cents=None):
    return {"trial_name": name, "trial_id": trial_id, "model": model, "agent": agent,
            "task_name": task, "reward": reward, "input_tokens": tin, "output_tokens": tout,
            "duration_seconds": duration, "started_at": start, "ended_at": "",
            "cost_cents": cost_cents}


def run(rows):
    out, errors, report, dropped = clean(rows, resolve_columns(COLS), TASKS)
    return out, errors, report, dropped


def test_row_becomes_shared_format():
    out, *_ = run([row("t1")])
    assert out == [{"model": "gpt-oss-20b", "task_set": "tb2", "task_id": "fix-git", "trial": 1,
                    "pass": 1, "tokens_in": 100, "tokens_out": 20, "wall_time": 30.0, "cost": None}]


def test_keeps_only_terminus_2():
    out, _, report, _ = run([row("t1"), row("t2", agent="claude-code")])
    assert [r["trial"] for r in out] == [1]
    assert report["dropped: not Terminus-2"] == 1


def test_drops_tasks_not_in_tb2_list_and_strips_path():
    out, _, report, _ = run([row("t1", task="terminal-bench/build-x"), row("t2", task="other")])
    assert [r["task_id"] for r in out] == ["build-x"]
    assert report["dropped: task not in tasks/tb2.txt"] == 1


def test_duplicate_trial_name_keeps_fuller_copy():
    full = row("t1", reward=1.0)
    bare = {**row("t1", reward=1.0), "trial_id": None, "started_at": None}
    out, _, report, _ = run([bare, full])
    assert len(out) == 1
    assert report["dropped: duplicate trial_name"] == 1


def test_trials_numbered_by_start_time_per_model_and_task():
    rows = [row("b", start="2025-11-01T12:00:00Z", reward=0),
            row("a", start="2025-11-01T11:00:00Z", reward=1),
            row("c", model="kimi-k2.5", start="2026-01-27T10:00:00Z")]
    out, *_ = run(rows)
    gpt = [(r["trial"], r["pass"]) for r in out if r["model"] == "gpt-oss-20b"]
    assert gpt == [(1, 1), (2, 0)]
    assert [r["trial"] for r in out if r["model"] == "kimi-k2.5"] == [1]


def test_zero_tokens_become_missing():
    out, *_ = run([row("t1", model="zai/glm-5", tin=0, tout=0)])
    assert out[0]["tokens_in"] is None and out[0]["tokens_out"] is None


def test_missing_reward_goes_to_errors_not_rows():
    out, errors, *_ = run([row("t1", reward=None)])
    assert out == []
    assert errors == [{"model": "gpt-oss-20b", "task_set": "tb2", "task_id": "fix-git",
                       "exception_type": "NoReward"}]


def test_cost_cents_become_dollars_and_zero_cost_is_missing():
    out, *_ = run([row("t1", cost_cents="250.0"), row("t2", task="build-x", cost_cents="0.0")])
    assert {r["task_id"]: r["cost"] for r in out} == {"fix-git": 2.5, "build-x": None}


def test_empty_strings_count_as_missing():
    full = row("t1")
    bare = {**row("t1"), "trial_id": "", "started_at": ""}
    out, *_ = run([bare, full])
    assert len(out) == 1


def test_partial_reward_is_a_fail():
    out, *_ = run([row("t1", reward=0.5)])
    assert out[0]["pass"] == 0


@pytest.mark.parametrize("name,alias", [
    ("together_ai/openai/gpt-oss-120b", "gpt-oss-120b"),
    ("openai/gpt-oss-20b", "gpt-oss-20b"),
    ("Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8", "qwen3-coder-480b"),
    ("moonshot/kimi-k2.5", "kimi-k2.5"),
    ("deepseek/deepseek-v3.2", "deepseek-v3.2"),
    ("zai/glm-5", "glm-5"),
    ("glm-5@zai", "glm-5"),
    ("gemini-2.5-flash@gemini", None),
    ("zai/glm-5.1", None),
    ("anthropic/claude-opus-4-1", None),
])
def test_model_alias(name, alias):
    assert model_alias(name) == alias


def test_unmapped_models_are_reported():
    _, _, _, dropped = run([row("t1", model="anthropic/claude-opus-4-1")])
    assert dropped == {"anthropic/claude-opus-4-1": 1}


def test_missing_required_column_names_real_columns():
    with pytest.raises(SystemExit, match="Columns in the data"):
        resolve_columns({"trial_name", "model"})


def test_main_end_to_end_on_jsonl(tmp_path, monkeypatch, capsys):
    src = tmp_path / "data.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in [row("t1"), row("t1", trial_id=None)]))
    out = tmp_path / "tb2_public.csv"
    monkeypatch.setattr("sys.argv", ["x", str(src), "--out", str(out)])
    monkeypatch.setattr("clean_public_tb2.ROOT", tmp_path)
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks/tb2.txt").write_text("fix-git\n")
    main()
    lines = out.read_text().splitlines()
    assert lines[0] == "model,task_set,task_id,trial,pass,tokens_in,tokens_out,wall_time,cost"
    assert lines[1] == "gpt-oss-20b,tb2,fix-git,1,1,100,20,30.0,"
    assert len(lines) == 2
