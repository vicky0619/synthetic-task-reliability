import json
from collections import Counter

import yaml

import make_job
import missing_trials as mt
import set_api_base


def test_missing_counts_and_skips_broken(tmp_path):
    res = tmp_path / "r.csv"
    res.write_text("model,task_set,task_id,trial,pass,tokens_in,tokens_out,wall_time,cost\n"
                   "m,tb2,a,1,1,,,,\nm,tb2,a,2,0,,,,\nm,tb2,b,1,0,,,,\nother,tb2,c,1,1,,,,\n")
    (tmp_path / "r.errors.csv").write_text("model,task_set,task_id,exception_type\n"
                                           "m,tb2,d,ImageBuildError\nm,tb2,c,APIConnectionError\n")
    tasks = tmp_path / "t.txt"
    tasks.write_text("a\nb\nc\nd\n")
    out = tmp_path / "rest.txt"
    need = mt.main([str(tasks), str(res), "--model", "m", "--task-set", "tb2", "--trials", "2",
                    "--out", str(out)])
    assert need == {"b": 1, "c": 2}
    assert out.read_text().split() == ["b", "c"]
    assert mt.missing(["d"], Counter(), 1) == {"d": 1}


def test_set_api_base_yaml_and_json(tmp_path, capsys):
    cfg = {"job_name": "j", "agents": [{"name": "terminus-2", "kwargs": {"api_base": "http://localhost:8001/v1"}}]}
    y = tmp_path / "j.yaml"
    y.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "o.yaml"
    set_api_base.main([str(y), "http://localhost:9000/v1", "--out", str(out)])
    assert yaml.safe_load(out.read_text())["agents"][0]["kwargs"]["api_base"] == "http://localhost:9000/v1"
    assert yaml.safe_load(y.read_text())["agents"][0]["kwargs"]["api_base"].endswith(":8001/v1")
    assert capsys.readouterr().out.strip() == "j"
    j = tmp_path / "config.json"
    j.write_text(json.dumps(cfg))
    set_api_base.main([str(j), "http://localhost:9001/v1"])
    assert json.loads(j.read_text())["agents"][0]["kwargs"]["api_base"] == "http://localhost:9001/v1"


def test_set_api_base_refuses_config_without_api_base(tmp_path):
    y = tmp_path / "j.yaml"
    y.write_text(yaml.safe_dump({"agents": [{"name": "oracle"}]}))
    try:
        set_api_base.main([str(y), "http://x/v1"])
    except SystemExit as e:
        assert "no agent" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def test_build_job_suffix():
    run_cfg = {"agent": {"name": "terminus-2"}, "trials": {"tb2": 3}, "n_concurrent_trials": 4,
               "retry": {}, "environment": {"type": "modal"}}
    models = {"m": {"model_name": "x"}}
    job = make_job.build_job("m", "tb2", "full", run_cfg, models, ["a"], suffix="-rerun1")
    assert job["job_name"] == "tb2__m__full-rerun1"
    try:
        make_job.build_job("m", "tb2", "full", run_cfg, models, ["a"], suffix="__x")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_matched_pair_settings_identical():
    models = yaml.safe_load((make_job.ROOT / "configs/models.yaml").read_text())
    q, n = models["qwen3-8b"], models["nemotron-terminal-8b"]
    assert q["model_info"] == n["model_info"]
    assert {k for k in q if k not in ("model_name", "api_base")} == {k for k in n if k not in ("model_name", "api_base")}


def test_set_api_base_job_dir_rewrites_trial_configs(tmp_path):
    job = tmp_path / "jobs" / "tb2__m__full"
    (job / "t1").mkdir(parents=True)
    (job / "t2").mkdir()
    kw = {"api_base": "http://localhost:8001/v1", "temperature": 0.7}
    (job / "config.json").write_text(json.dumps({"job_name": "tb2__m__full", "agents": [{"kwargs": dict(kw)}]}))
    for t in ("t1", "t2"):
        (job / t / "config.json").write_text(json.dumps({"trial_name": t, "agent": {"kwargs": dict(kw)}}))
    set_api_base.main(["--job-dir", str(job), "http://localhost:9999/v1"])
    assert json.loads((job / "config.json").read_text())["agents"][0]["kwargs"]["api_base"].endswith(":9999/v1")
    for t in ("t1", "t2"):
        k = json.loads((job / t / "config.json").read_text())["agent"]["kwargs"]
        assert k == {"api_base": "http://localhost:9999/v1", "temperature": 0.7}


def test_write_by_need_splits_tasks_by_missing_trials(tmp_path):
    out = tmp_path / "rest.txt"
    paths = mt.write_by_need({"a": 1, "b": 3, "c": 1}, out)
    assert [p.name for p in paths] == ["rest.need1.txt", "rest.need3.txt"]
    assert paths[0].read_text().split() == ["a", "c"]
    assert paths[1].read_text().split() == ["b"]


def test_make_rerun_sums_rounds_and_skips_broken(tmp_path):
    import make_rerun as mr
    rows = "model,task_set,task_id,trial,pass\n"
    (tmp_path / "e5_tb2.csv").write_text(rows + "m,tb2,a,1,0\nm,tb2,b,1,0\n")
    (tmp_path / "e5_tb2.errors.csv").write_text("model,task_set,task_id,exception_type\nm,tb2,c,ImageBuildError\n")
    (tmp_path / "e5_tb2.rerun2.csv").write_text(rows + "m,tb2,a,1,1\n")
    csvs = mr.result_csvs(tmp_path, "e5_tb2", ["rerun2", "rerun3"])
    assert [p.name for p in csvs] == ["e5_tb2.csv", "e5_tb2.rerun2.csv"]
    assert mr.plan_pair("m", "tb2", csvs, ["a", "b", "c", "d"], 3) == {"a": 1, "b": 2, "d": 3}
