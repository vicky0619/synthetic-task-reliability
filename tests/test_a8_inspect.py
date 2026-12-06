import json

from a8_inspect import inspect


def test_inspect_shows_task_and_failing_tests(tmp_path):
    task = tmp_path / "tasks" / "terminalworld" / "tw_1"
    (task / "tests").mkdir(parents=True)
    (task / "instruction.md").write_text("Do the thing.")
    (task / "tests" / "test_state.py").write_text("def test_a(): pass")
    trial = tmp_path / "jobs" / "terminalworld__m__full" / "tw_1__abc"
    (trial / "verifier").mkdir(parents=True)
    (trial / "agent").mkdir()
    (trial / "verifier" / "ctrf.json").write_text(json.dumps({"results": {"tests": [
        {"name": "test_state.py::test_a", "status": "failed"},
        {"name": "test_state.py::test_b", "status": "passed"}]}}))
    (trial / "verifier" / "test-stdout.txt").write_text("x\nE   AssertionError: wrong path\n")
    (trial / "agent" / "trajectory.json").write_text(json.dumps({"steps": [
        {"source": "agent", "message": "Done, task complete."}, {"source": "agent", "message": ""}]}))
    csv_path = tmp_path / "trials.csv"
    csv_path.write_text("source,model,task_set,task_id,job,trial_name,outcome,n_steps\n"
                        "ours,m,terminalworld,tw_1,terminalworld__m__full,tw_1__abc,wrong_output,2\n"
                        "ours,m,terminalworld,tw_2,terminalworld__m__full,tw_2__x,pass,1\n")
    out = inspect("terminalworld", "tw_1", csv_path, [tmp_path / "jobs"], tmp_path / "tasks", tmp_path)
    assert "Do the thing." in out and "def test_a" in out
    assert "failed 1/2: ['test_a']" in out
    assert "AssertionError: wrong path" in out
    assert "last: Done, task complete." in out
    assert "tw_2" not in out
