"""Run one task set on a temporary Fireworks dedicated deployment, then delete it.

For models that Fireworks serves only as on-demand deployments (DeepSeek-V3.2). Steps:
create the deployment, wait until READY, run a 1-trial smoke, run the full job, delete
the deployment, terminate leftover Modal sandboxes, collect results. The deployment is
deleted on every exit path (success, error, Ctrl-C, time cap). Billing is per GPU-second
while the deployment exists, so always set --max-minutes.

Usage (keys loaded with `set -a; . ./.env; set +a`):
  uv run python scripts/run_fireworks_deployment.py --alias deepseek-v3.2 --task-set nemotron \
      --max-minutes 120 [--concurrency 32] [--tasks tasks/nemotron.txt] [--attempts N]
  uv run python scripts/run_fireworks_deployment.py --cleanup     # delete leftover deployments

If the run stops early (failed smoke, signal), results are not collected automatically; run
`scripts/collect_results.py --out results/<job>.csv jobs/<job>` by hand.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_job import build_job  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.fireworks.ai/v1"
INFER = "https://api.fireworks.ai/inference/v1/chat/completions"
PREFIX = "str-"  # every deployment this script creates starts with this


def deployment_body(model):
    """Request body for POST /accounts/<acct>/deployments, from a models.yaml entry."""
    return {
        "baseModel": model["fireworks_base_model"],
        "deploymentShape": model["fireworks_shape"],
        "displayName": "synthetic-task-reliability",
        # Scale to zero after 5 idle minutes, so a dead or sleeping client stops the billing.
        "minReplicaCount": 0,
        "maxReplicaCount": 1,
        "autoscalingPolicy": {"scaleToZeroWindow": "300s"},
    }


def stall_reason(now, last_tick, last_progress, stall_minutes):
    """Why the run should stop, or None. A tick gap over 5 min means the machine was suspended
    (sandbox connections are dead after that); no new result for stall_minutes means stuck."""
    if now - last_tick > 300:
        return f"machine was suspended for {(now - last_tick) / 60:.0f} min"
    if now - last_progress > stall_minutes * 60:
        return f"no trial finished for {stall_minutes} min"
    return None


def deployment_job(alias, task_set, run_cfg, models, task_ids, model_name, attempts, concurrency, tier):
    """Harbor job dict for this run: build_job with the deployment's model name."""
    m = dict(models[alias], model_name=model_name)
    job = build_job(alias, task_set, "full", run_cfg, {**models, alias: m}, task_ids)
    job["job_name"] = f"{task_set}__{alias}__{tier}"
    job["n_attempts"] = attempts
    job["n_concurrent_trials"] = concurrency
    return job


def _req(method, url, key, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            code, raw = resp.status, resp.read()
    except urllib.error.HTTPError as e:
        code, raw = e.code, e.read()
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return 0, {"error": str(e)}
    try:
        return code, json.loads(raw or b"{}")
    except ValueError:
        return code, {"raw": raw[:300].decode(errors="replace")}


def account(key):
    code, d = _req("GET", f"{API}/accounts", key)
    if code != 200 or not d.get("accounts"):
        sys.exit(f"cannot read Fireworks account (HTTP {code}); check FIREWORKS_AI_API_KEY")
    return d["accounts"][0]["name"]  # accounts/<id>


def delete(key, name):
    """Delete and confirm. Returns True once the deployment is gone or DELETING."""
    for i in range(6):
        code, _ = _req("DELETE", f"{API}/{name}?ignoreChecks=true", key)
        gcode, d = _req("GET", f"{API}/{name}", key)
        state = d.get("state")
        print(f"[deploy] delete {name}: HTTP {code}, now {gcode} {state}", flush=True)
        if gcode == 404 or state in ("DELETING", "DELETED"):
            return True
        time.sleep(10 * (i + 1))
    print("!" * 70 + f"\nDEPLOYMENT MAY STILL BE RUNNING AND BILLING: {name}\n"
          "Run: uv run python scripts/run_fireworks_deployment.py --cleanup\n"
          "and check the Fireworks dashboard.\n" + "!" * 70, flush=True)
    return False


def cleanup(key):
    acct = account(key)
    _, d = _req("GET", f"{API}/{acct}/deployments", key)
    for dep in d.get("deployments", []):
        if dep["name"].split("/")[-1].startswith(PREFIX) and dep.get("state") not in ("DELETING", "DELETED"):
            delete(key, dep["name"])


def kill_leftover_sandboxes(job_dirs):
    """Terminate this run's Harbor sandboxes left running on Modal (a known leak after failed
    runs). Only sandboxes whose session id matches a trial directory of these jobs."""
    trials = {p.name for d in job_dirs if d.exists() for p in d.iterdir() if p.is_dir()}
    try:
        import modal
        app = modal.App.lookup("__harbor__")
        for sb in modal.Sandbox.list(app_id=app.app_id):
            sid = (sb.get_tags() or {}).get("harbor.session_id", "")
            mine = any(sid.startswith(t + "__") for t in trials)  # <trial>__env, <trial>__verifier__*
            if sb.poll() is None and mine:
                print(f"[modal] terminating leftover sandbox {sb.object_id}", flush=True)
                sb.terminate()
    except Exception as e:  # report, never block the deployment delete
        print(f"[modal] could not check sandboxes: {e}", flush=True)


def run_harbor(job, path, deadline, stall_minutes):
    path.write_text(yaml.safe_dump(job, sort_keys=False))
    p = subprocess.Popen(["harbor", "run", "-c", str(path)], cwd=ROOT, start_new_session=True)
    jobdir = ROOT / "jobs" / job["job_name"]
    done = 0
    last_tick = last_progress = time.time()
    try:
        while p.poll() is None:
            now = time.time()
            if now > deadline:
                print("[run] time cap reached, stopping harbor", flush=True)
                return "capped"
            n = len(list(jobdir.glob("*/result.json")))
            if n > done:
                done, last_progress = n, now
            why = stall_reason(now, last_tick, last_progress, stall_minutes)
            if why:
                print(f"[run] stopping: {why} ({done} trials done)", flush=True)
                return "stalled"
            last_tick = now
            time.sleep(10)
        return p.returncode
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGINT)
            try:
                p.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias")
    ap.add_argument("--task-set", choices=("terminalworld", "nemotron", "tb2"))
    ap.add_argument("--tasks", help="task list file (default tasks/<task-set>.txt)")
    ap.add_argument("--attempts", type=int, help="trials per task (default from configs/run.yaml)")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--smoke-task", help="task for the 1-trial smoke (default: first task); pick a quick one")
    ap.add_argument("--max-minutes", type=float, help="cap from creation to delete (overshoot up to ~3 min)")
    ap.add_argument("--stall-minutes", type=float, default=30, help="stop if no trial finishes for this long")
    ap.add_argument("--ready-minutes", type=float, default=40, help="give up if not READY by then")
    ap.add_argument("--cleanup", action="store_true", help="delete leftover deployments and exit")
    a = ap.parse_args()
    key = os.environ.get("FIREWORKS_AI_API_KEY") or sys.exit("FIREWORKS_AI_API_KEY not set (load .env)")
    if a.cleanup:
        return cleanup(key)
    if not (a.alias and a.task_set and a.max_minutes):
        ap.error("--alias, --task-set and --max-minutes are required")

    run_cfg = yaml.safe_load((ROOT / "configs/run.yaml").read_text())
    models = yaml.safe_load((ROOT / "configs/models.yaml").read_text())
    ids = (ROOT / (a.tasks or f"tasks/{a.task_set}.txt")).read_text().split()
    attempts = a.attempts or run_cfg["trials"][a.task_set]
    acct = account(key)
    dep_id = f"{PREFIX}{a.alias.replace('.', 'p')}-{a.task_set[:4]}-{int(time.time())}"
    name = f"{acct}/deployments/{dep_id}"
    model_name = f"fireworks_ai/{name}"
    t0 = time.time()
    deadline = t0 + a.max_minutes * 60
    out = ROOT / "jobs"
    out.mkdir(exist_ok=True)

    run_tag = dep_id.rsplit("-", 1)[-1]
    smoke = deployment_job(a.alias, a.task_set, run_cfg, models, [a.smoke_task or ids[0]], model_name, 1, 1, f"smoke-{run_tag}")
    job = deployment_job(a.alias, a.task_set, run_cfg, models, ids, model_name, attempts, a.concurrency, f"full-{run_tag}")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("SIGTERM"))
    try:
        code, d = _req("POST", f"{API}/{acct}/deployments?deploymentId={dep_id}", key, deployment_body(models[a.alias]))
        if code != 200:
            sys.exit(f"create returned HTTP {code} {d}")  # finally still deletes, in case it was created
        print(f"[deploy] created {name}; cap {a.max_minutes} min (+ about 3 min to stop)", flush=True)
        while True:
            _, s = _req("GET", f"{API}/{name}", key)
            el = (time.time() - t0) / 60
            print(f"[deploy] t+{el:.1f} min {s.get('state')} {s.get('status', {}).get('message', '')}", flush=True)
            if s.get("state") == "READY":
                wcode, _ = _req("POST", INFER, key, {"model": name, "max_tokens": 3,
                                                     "messages": [{"role": "user", "content": "ok"}]})
                print(f"[deploy] warm-up call: HTTP {wcode}", flush=True)
                if wcode == 200:
                    break
            if s.get("state") in ("FAILED", "DELETING", "DELETED") or el > a.ready_minutes or time.time() > deadline:
                sys.exit("deployment did not become READY")
            time.sleep(30)

        rc = run_harbor(smoke, out / f"{smoke['job_name']}.yaml", deadline, a.stall_minutes)
        results = list((out / smoke["job_name"]).glob("*/result.json"))
        t = json.loads(results[0].read_text()) if results else {}
        exc = (t.get("exception_info") or {}).get("exception_type")
        # A task's own timeout is a normal (failed) trial, not a broken setup; the smoke only has to
        # show that the agent reached the model.
        ok = exc in (None, "AgentTimeoutError") and (t.get("agent_result") or {}).get("n_input_tokens", 0) > 0
        if rc != 0 or not ok:
            sys.exit(f"smoke failed (rc={rc}); see jobs/{smoke['job_name']}")
        print("[run] smoke ok, starting full job", flush=True)

        rc = run_harbor(job, out / f"{job['job_name']}.yaml", deadline, a.stall_minutes)
        print(f"[run] harbor finished: {rc}", flush=True)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # never let a second signal abort cleanup
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            delete(key, name)
        except Exception as e:
            print(f"!!! delete raised {e}; run --cleanup now", flush=True)
        kill_leftover_sandboxes([out / smoke["job_name"], out / job["job_name"]])
        print(f"[deploy] deployment lived {(time.time() - t0) / 60:.1f} min", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/collect_results.py"), "--out",
                    str(ROOT / f"results/{job['job_name']}.csv"), str(out / job["job_name"])])


if __name__ == "__main__":
    main()
