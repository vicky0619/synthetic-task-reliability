"""E8: cheap single-turn coding baseline on LiveCodeBench v6 (175 problems, contests Jan-Apr 2025).

Each model gets each problem once, as one prompt, and answers once (no agent, no terminal).
Two separate steps, so that calling models and running model-written code stay apart:

  generate  ask one model for one solution per problem. Raw replies go to data/e8/gen/<model>.jsonl.
            Re-running resumes: answered problems are skipped, failed API calls are retried.
  grade     pull the code out of each reply and run it against the problem's tests with
            LiveCodeBench's own grader (scripts/lcb_testing_util.py). Writes results/e8_lcb.csv
            in the shared format (task_set = "e8", one trial).

Prompt, code extraction and pass rule follow LiveCodeBench: its generic prompt, the code is the
last ``` block, and a problem passes only if every test passes. Settings are in configs/e8.yaml.

Grading runs code written by models. The grader blocks some destructive calls but is NOT a
sandbox (see its reliability_guard docstring). Run `grade` in a container, for example:
  docker run --rm --network none -v "$PWD":/w -w /w python:3.12 python scripts/e8_lcb.py grade

Usage:
  uv run hf download livecodebench/code_generation_lite test6.jsonl --repo-type dataset --local-dir data/lcb
  uv run python scripts/e8_lcb.py generate --model gpt-oss-120b
  python scripts/e8_lcb.py grade                    # every model with saved replies
"""
import argparse
import base64
import json
import multiprocessing
import pickle
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from collect_results import COLUMNS, ERROR_COLUMNS, _write

ROOT = Path(__file__).resolve().parent.parent
PROBLEMS = ROOT / "data/lcb/test6.jsonl"
GEN_DIR = ROOT / "data/e8/gen"
GRADED_DIR = ROOT / "data/e8/graded"
OUT = ROOT / "results/e8_lcb.csv"

# LiveCodeBench's generic prompt (lcb_runner/prompts/code_generation.py).
SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) "
          "and will generate a correct Python program that matches the specification and passes all tests.")
WITH_STARTER = ("You will use the following starter code to write the solution to the problem and "
                "enclose your code within delimiters.")
WITHOUT_STARTER = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not "
                   "directly test on the sample inputs). Enclose your code within delimiters as follows. "
                   "Ensure that when the python program runs, it reads the inputs, runs the algorithm and "
                   "writes output to STDOUT.")


# ---------- problems ----------

def load_problems(path=PROBLEMS):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _private_tests(raw):
    """Private tests are plain JSON or base64(zlib(pickle(JSON string))), as in LiveCodeBench.
    pickle runs code when loading, so only use this on the official dataset file."""
    try:
        return json.loads(raw)
    except ValueError:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))


def eval_sample(problem):
    """The grader's input: all public and private tests, plus the function name for LeetCode."""
    tests = json.loads(problem["public_test_cases"]) + _private_tests(problem["private_test_cases"])
    meta = json.loads(problem.get("metadata") or "{}")
    return {"input_output": json.dumps({
        "inputs": [t["input"] for t in tests],
        "outputs": [t["output"] for t in tests],
        "fn_name": meta.get("func_name"),
    })}


def build_prompt(problem):
    prompt = f"### Question:\n{problem['question_content']}\n\n"
    if problem.get("starter_code"):
        prompt += f"### Format: {WITH_STARTER}\n```python\n{problem['starter_code']}\n```\n\n"
    else:
        prompt += f"### Format: {WITHOUT_STARTER}\n```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


def extract_code(reply):
    """Code between the last two ``` lines; empty if there is no complete block."""
    lines = (reply or "").split("\n")
    fences = [i for i, line in enumerate(lines) if "```" in line]
    if len(fences) < 2:
        return ""
    return "\n".join(lines[fences[-2] + 1:fences[-1]])


# ---------- generate ----------

def model_config(alias, e8_cfg, models):
    """Shared model entry from configs/models.yaml, with E8 overrides on top."""
    cfg = {**models.get(alias, {}), **(e8_cfg.get("overrides") or {}).get(alias, {})}
    if "model_name" not in cfg:
        raise SystemExit(f"No model_name for {alias!r} in configs/models.yaml or configs/e8.yaml overrides")
    return cfg


def litellm_caller(cfg, e8_cfg):
    import litellm

    def call(messages):
        kwargs = {"model": cfg["model_name"], "messages": messages,
                  "temperature": e8_cfg["temperature"], "max_tokens": e8_cfg["max_tokens"],
                  "timeout": e8_cfg.get("request_timeout", 900), "num_retries": 2}
        if cfg.get("api_base"):
            kwargs["api_base"] = cfg["api_base"]
            if "localhost" in cfg["api_base"]:
                kwargs["api_key"] = "EMPTY"  # local vLLM needs no key, but LiteLLM wants one
        resp = litellm.completion(**kwargs)
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        return {"reply": choice.message.content or "", "finish_reason": choice.finish_reason,
                "tokens_in": getattr(usage, "prompt_tokens", None),
                "tokens_out": getattr(usage, "completion_tokens", None)}
    return call


def _cost(rec, cfg):
    pin, pout = cfg.get("usd_per_mtok_in"), cfg.get("usd_per_mtok_out")
    if pin is None or pout is None or rec.get("tokens_in") is None or rec.get("tokens_out") is None:
        return None
    return round((rec["tokens_in"] * pin + rec["tokens_out"] * pout) / 1e6, 6)


def _read_jsonl(path):
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def latest_by_task(records):
    """Last record per task_id (a retry after an error replaces the error)."""
    return {r["task_id"]: r for r in records}


def generate(alias, problems, call, out_path, cfg=None, workers=8):
    done = {t for t, r in latest_by_task(_read_jsonl(out_path)).items() if not r.get("error")}
    todo = [p for p in problems if p["question_id"] not in done]
    print(f"{alias}: {len(done)} already answered, {len(todo)} to ask")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def ask(p):
        start = time.time()
        try:
            rec = call(build_prompt(p))
            rec["error"] = None
        except Exception as e:  # keep going; the error is saved and retried on the next run
            rec = {"reply": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        rec.update(task_id=p["question_id"], model=alias, wall_time=round(time.time() - start, 1))
        rec["cost"] = _cost(rec, cfg or {})
        with lock, open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    with ThreadPoolExecutor(workers) as ex:
        recs = list(ex.map(ask, todo))
    n_err = sum(1 for r in recs if r["error"])
    print(f"{alias}: asked {len(recs)}, {n_err} API errors (re-run to retry them)")


# ---------- grade ----------

def _run(sample, code, timeout, result):
    from lcb_testing_util import run_test
    res, _meta = run_test(sample, test=code, debug=False, timeout=timeout)
    result.append(list(res))


def check_correctness(sample, code, timeout=6):
    """Run the tests in a child process with an overall time limit, as LiveCodeBench's
    compute_code_generation_metrics.check_correctness does. True per passing test."""
    n_tests = len(json.loads(sample["input_output"])["inputs"])
    with multiprocessing.Manager() as m:
        result = m.list()
        p = multiprocessing.Process(target=_run, args=(sample, code, timeout, result))
        p.start()
        p.join(timeout=(timeout + 1) * n_tests + 5)
        if p.is_alive():
            p.kill()
            p.join()
        return list(result[0]) if result else [-1] * n_tests


def passed(results):
    return bool(results) and all(r is True for r in results)


def grade_model(gen_path, samples, timeout=6, workers=4):
    """Grade one model's replies. Returns {task_id: graded record}."""
    recs = latest_by_task(_read_jsonl(gen_path))

    def one(rec):
        out = {k: rec.get(k) for k in ("task_id", "model", "tokens_in", "tokens_out", "wall_time",
                                       "cost", "finish_reason", "error")}
        if rec.get("error"):
            out["pass"] = None
            return out
        code = extract_code(rec["reply"])
        out["no_code"] = not code
        out["pass"] = int(bool(code) and passed(check_correctness(samples[rec["task_id"]], code, timeout)))
        return out

    with ThreadPoolExecutor(workers) as ex:
        graded = list(ex.map(one, [r for r in recs.values() if r["task_id"] in samples]))
    return {g["task_id"]: g for g in graded}


def to_rows(graded_by_model):
    rows, errors = [], []
    for model, graded in sorted(graded_by_model.items()):
        for tid, g in sorted(graded.items()):
            if g["pass"] is None:
                errors.append({"model": model, "task_set": "e8", "task_id": tid,
                               "exception_type": (g.get("error") or "NoReply").split(":")[0]})
                continue
            rows.append({"model": model, "task_set": "e8", "task_id": tid, "trial": 1,
                         "pass": g["pass"], "tokens_in": g.get("tokens_in"),
                         "tokens_out": g.get("tokens_out"), "wall_time": g.get("wall_time"),
                         "cost": g.get("cost")})
    return rows, errors


def summary(graded_by_model, n_problems):
    print(f"\n{'model':22s} graded  pass rate  no code  cut off  api errors")
    for model, graded in sorted(graded_by_model.items()):
        ok = [g for g in graded.values() if g["pass"] is not None]
        rate = sum(g["pass"] for g in ok) / len(ok) if ok else 0
        print(f"{model:22s} {len(ok):3d}/{n_problems}  {rate:9.3f}  {sum(bool(g.get('no_code')) for g in ok):7d}"
              f"  {sum(g.get('finish_reason') == 'length' for g in ok):7d}  {len(graded) - len(ok):10d}")


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--model", required=True, help="alias from configs/models.yaml")
    g.add_argument("--limit", type=int, help="only the first N problems (smoke test)")
    g.add_argument("--workers", type=int, default=8)
    r = sub.add_parser("grade")
    r.add_argument("--model", help="grade only this model (default: all with saved replies)")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--timeout", type=int, default=6, help="seconds per test, LiveCodeBench default")
    args = ap.parse_args()

    problems = load_problems()
    if args.cmd == "generate":
        import yaml
        e8_cfg = yaml.safe_load((ROOT / "configs/e8.yaml").read_text())
        models = yaml.safe_load((ROOT / "configs/models.yaml").read_text())
        cfg = model_config(args.model, e8_cfg, models)
        todo = problems[:args.limit] if args.limit else problems
        generate(args.model, todo, litellm_caller(cfg, e8_cfg), GEN_DIR / f"{args.model}.jsonl",
                 cfg=cfg, workers=args.workers)
        return

    samples = {p["question_id"]: eval_sample(p) for p in problems}
    GRADED_DIR.mkdir(parents=True, exist_ok=True)
    paths = [GEN_DIR / f"{args.model}.jsonl"] if args.model else sorted(GEN_DIR.glob("*.jsonl"))
    for path in paths:
        graded = grade_model(path, samples, timeout=args.timeout, workers=args.workers)
        (GRADED_DIR / f"{path.stem}.json").write_text(json.dumps(graded))
        print(f"graded {path.stem}: {len(graded)} replies")
    # The CSV always covers every model graded so far.
    all_graded = {p.stem: json.loads(p.read_text()) for p in sorted(GRADED_DIR.glob("*.json"))}
    rows, errors = to_rows(all_graded)
    _write(OUT, COLUMNS, rows)
    _write(OUT.with_suffix(".errors.csv"), ERROR_COLUMNS, errors)
    summary(all_graded, len(problems))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
