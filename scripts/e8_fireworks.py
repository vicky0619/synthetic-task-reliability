"""E8 generation for DeepSeek-V3.2, which Fireworks serves only as a dedicated deployment
(the same 8xH200 deployment as E4, configs/models.yaml). The other five models run on Babel.

Rents a temporary deployment, runs `e8_lcb.py generate` against it, and deletes it on every
exit path (success, error, Ctrl-C, time cap). Creating, waiting and deleting reuse
scripts/run_fireworks_deployment.py. Billing is per GPU-hour while the deployment exists, so
--max-minutes is required. Keep the laptop awake (caffeinate) until it finishes.

The model's entry (configs/models.yaml, or configs/e8.yaml overrides) needs fireworks_base_model,
fireworks_shape and usd_per_hour. Use --workers 16: 32 parallel requests overloaded the single replica
("no healthy upstream" errors). Failed problems are retried by running the same command again.

Usage (keys loaded with `set -a; source .env; set +a`):
  caffeinate -dims uv run python scripts/e8_fireworks.py --alias deepseek-v3.2 --max-minutes 60 --workers 16
  uv run python scripts/run_fireworks_deployment.py --cleanup     # if anything was left behind
Then grade as usual: python scripts/e8_lcb.py grade
"""
import argparse
import os
import signal
import sys
import threading
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e8_lcb  # noqa: E402
import run_fireworks_deployment as rfd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def wait_ready(key, name, t0, ready_minutes, deadline, req=None, sleep=time.sleep):
    """Poll until READY and a warm-up call answers. Returns True when usable."""
    req = req or rfd._req
    while True:
        _, s = req("GET", f"{rfd.API}/{name}", key)
        el = (time.time() - t0) / 60
        print(f"[deploy] t+{el:.1f} min {s.get('state')} {s.get('status', {}).get('message', '')}", flush=True)
        if s.get("state") == "READY":
            code, _ = req("POST", rfd.INFER, key, {"model": name, "max_tokens": 3,
                                                   "messages": [{"role": "user", "content": "ok"}]})
            print(f"[deploy] warm-up call: HTTP {code}", flush=True)
            if code == 200:
                return True
        if s.get("state") in ("FAILED", "DELETING", "DELETED") or el > ready_minutes or time.time() > deadline:
            return False
        sleep(30)


def run_with_deployment(alias, cfg, e8_cfg, problems, key, max_minutes, ready_minutes=40, workers=32,
                        req=None, delete=None, acct=None, generate=None, make_caller=None,
                        out_path=None):
    """Create the deployment, generate, always delete. Returns minutes the deployment lived.
    req/delete/acct/generate/make_caller are replaceable for tests."""
    req, delete = req or rfd._req, delete or rfd.delete
    generate = generate or e8_lcb.generate
    make_caller = make_caller or e8_lcb.litellm_caller
    out_path = out_path or e8_lcb.GEN_DIR / f"{alias}.jsonl"
    acct = acct or rfd.account(key)
    dep_id = f"{rfd.PREFIX}{alias.replace('.', 'p')}-e8-{int(time.time())}"
    name = f"{acct}/deployments/{dep_id}"
    t0 = time.time()
    deadline = t0 + max_minutes * 60
    try:
        code, d = req("POST", f"{rfd.API}/{acct}/deployments?deploymentId={dep_id}", key, rfd.deployment_body(cfg))
        if code != 200:
            raise SystemExit(f"create returned HTTP {code} {d}")
        print(f"[deploy] created {name}; cap {max_minutes} min", flush=True)
        if not wait_ready(key, name, t0, ready_minutes, deadline, req=req):
            raise SystemExit("deployment did not become READY")
        # Per-token prices do not apply on a deployment: rows get no cost; the total is printed below.
        run_cfg = {k: v for k, v in cfg.items() if not k.startswith("usd_per_mtok")}
        run_cfg["model_name"] = f"fireworks_ai/{name}"
        worker = threading.Thread(daemon=True, target=generate,
                                  args=(alias, problems, make_caller(run_cfg, e8_cfg), out_path),
                                  kwargs={"cfg": run_cfg, "workers": workers})
        worker.start()
        while worker.is_alive():
            if time.time() > deadline:
                raise SystemExit("time cap reached; unanswered problems are retried on the next run")
            worker.join(timeout=max(0.05, min(10, deadline - time.time())))
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # never let a second Ctrl-C abort the delete
        try:
            delete(key, name)
        except Exception as e:
            print(f"!!! delete raised {e}; run scripts/run_fireworks_deployment.py --cleanup now", flush=True)
        lived = (time.time() - t0) / 60
        rate = cfg.get("usd_per_hour")
        cost = f", about ${lived / 60 * rate:.2f} at ${rate}/h" if rate else ""
        print(f"[deploy] deployment lived {lived:.1f} min{cost}", flush=True)
        signal.signal(signal.SIGINT, signal.default_int_handler)
    return lived


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True)
    ap.add_argument("--max-minutes", type=float, required=True, help="cap from creation to delete")
    ap.add_argument("--ready-minutes", type=float, default=40, help="give up if not READY by then")
    ap.add_argument("--limit", type=int, help="only the first N problems (smoke test)")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    key = os.environ.get("FIREWORKS_AI_API_KEY") or sys.exit("FIREWORKS_AI_API_KEY not set (load .env)")
    e8_cfg = yaml.safe_load((ROOT / "configs/e8.yaml").read_text())
    models = yaml.safe_load((ROOT / "configs/models.yaml").read_text())
    cfg = e8_lcb.model_config(a.alias, e8_cfg, models)
    missing = [k for k in ("fireworks_base_model", "fireworks_shape", "usd_per_hour") if not cfg.get(k)]
    if missing:
        sys.exit(f"{a.alias} needs {missing} in configs/e8.yaml overrides (or configs/models.yaml)")
    problems = e8_lcb.load_problems()
    if a.limit:
        problems = problems[:a.limit]
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("SIGTERM"))
    run_with_deployment(a.alias, cfg, e8_cfg, problems, key, a.max_minutes, a.ready_minutes, a.workers)


if __name__ == "__main__":
    main()
