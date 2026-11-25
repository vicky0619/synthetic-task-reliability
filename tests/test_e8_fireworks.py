import pytest

import e8_fireworks
from e8_fireworks import run_with_deployment, wait_ready

CFG = {"fireworks_base_model": "accounts/fireworks/models/deepseek-v3p2",
       "fireworks_shape": "accounts/fireworks/deploymentShapes/x", "usd_per_hour": 64,
       "usd_per_mtok_in": 0.15, "usd_per_mtok_out": 0.6}


class FakeAPI:
    """Stands in for Fireworks: records calls, returns scripted states."""
    def __init__(self, create=200, states=("CREATING", "READY"), warm=200):
        self.create, self.states, self.warm = create, list(states), warm
        self.calls, self.deleted = [], []

    def req(self, method, url, key, body=None):
        self.calls.append((method, url, body))
        if method == "POST" and "deployments?" in url:
            return self.create, {}
        if method == "GET":
            return 200, {"state": self.states.pop(0) if len(self.states) > 1 else self.states[0]}
        return self.warm, {}

    def delete(self, key, name):
        self.deleted.append(name)
        return True


def run(api, generate=None, max_minutes=5, **kw):
    seen = {}

    def gen(alias, problems, call, out_path, cfg=None, workers=1):
        seen.update(cfg=cfg, call=call)

    return seen, run_with_deployment("deepseek-v3.2", CFG, {}, [], "k", max_minutes, req=api.req,
                                     delete=api.delete, acct="accounts/me", generate=generate or gen,
                                     make_caller=lambda cfg, e8: f"caller for {cfg['model_name']}",
                                     out_path="unused", **kw)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(e8_fireworks.time, "sleep", lambda s: None)
    monkeypatch.setattr(e8_fireworks, "wait_ready", lambda *a, **k: wait_ready(*a[:5], req=k["req"],
                                                                                sleep=lambda s: None))


def test_success_generates_against_deployment_then_deletes():
    api = FakeAPI()
    seen, lived = run(api)
    assert api.deleted and api.deleted[0].startswith("accounts/me/deployments/str-deepseek-v3p2-e8-")
    assert seen["cfg"]["model_name"] == "fireworks_ai/" + api.deleted[0]
    assert "usd_per_mtok_in" not in seen["cfg"]  # per-token prices do not apply on a deployment
    create = [c for c in api.calls if c[0] == "POST" and "deployments?" in c[1]][0]
    assert create[2]["baseModel"] == CFG["fireworks_base_model"]
    assert create[2]["minReplicaCount"] == 0  # scales to zero when idle


def test_failed_create_still_deletes():
    api = FakeAPI(create=403)
    with pytest.raises(SystemExit, match="HTTP 403"):
        run(api)
    assert len(api.deleted) == 1


def test_never_ready_still_deletes():
    api = FakeAPI(states=("FAILED",))
    with pytest.raises(SystemExit, match="READY"):
        run(api)
    assert len(api.deleted) == 1


def test_error_during_generation_still_deletes():
    api = FakeAPI()

    def boom(*a, **k):
        raise RuntimeError("network down")
    run(api, generate=boom)  # the error is in the worker thread; the deployment still goes
    assert len(api.deleted) == 1


def test_time_cap_stops_and_deletes():
    api = FakeAPI()

    import threading

    def slow(*a, **k):
        threading.Event().wait(1.0)  # not time.sleep, which the fixture turns off
    with pytest.raises(SystemExit, match="time cap"):
        run(api, generate=slow, max_minutes=0.003)  # ~0.2 s cap
    assert len(api.deleted) == 1
