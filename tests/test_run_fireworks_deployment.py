import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from run_fireworks_deployment import deployment_body, deployment_job  # noqa: E402

RUN = {"environment": {"type": "modal"}, "n_concurrent_trials": 16, "retry": {"max_retries": 2},
       "agent": {"name": "terminus-2", "kwargs": {"temperature": 0.7}},
       "trials": {"tb2": 3, "terminalworld": 2, "nemotron": 1}}
MODELS = {"ds": {"model_name": "fireworks_ai/accounts/<account>/deployments/<x>",
                 "fireworks_base_model": "accounts/fireworks/models/deepseek-v3p2",
                 "fireworks_shape": "accounts/fireworks/deploymentShapes/deepseek-v3p2-throughput",
                 "model_info": {"max_input_tokens": 163840, "max_output_tokens": 163840}}}


def test_deployment_body_pins_shape_and_one_replica():
    b = deployment_body(MODELS["ds"])
    assert b["baseModel"] == "accounts/fireworks/models/deepseek-v3p2"
    assert b["deploymentShape"].endswith("deepseek-v3p2-throughput")
    assert b["minReplicaCount"] == 1 and b["maxReplicaCount"] == 1


def test_deployment_job_uses_deployment_and_frozen_knobs():
    j = deployment_job("ds", "nemotron", RUN, MODELS, ["t1", "t2"],
                       "fireworks_ai/accounts/a/deployments/d", 1, 32, "full-123")
    agent = j["agents"][0]
    assert agent["model_name"] == "fireworks_ai/accounts/a/deployments/d"
    assert agent["kwargs"]["temperature"] == 0.7
    assert agent["kwargs"]["model_info"]["max_input_tokens"] == 163840
    assert "max_turns" not in agent["kwargs"]
    assert j["job_name"] == "nemotron__ds__full-123"
    assert j["n_attempts"] == 1 and j["n_concurrent_trials"] == 32
    assert j["datasets"][0]["task_names"] == ["t1", "t2"]
    assert MODELS["ds"]["model_name"].endswith("<x>")  # input not mutated
