import base64
import json
import pickle
import zlib

import e8_lcb
from e8_lcb import (build_prompt, check_correctness, eval_sample, extract_code, generate,
                    grade_model, latest_by_task, model_config, passed, to_rows)


def stdin_problem(qid="abc001_a"):
    tests = [{"input": "2 3\n", "output": "5\n", "testtype": "stdin"}]
    private = [{"input": "10 -4\n", "output": "6\n", "testtype": "stdin"}]
    packed = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(private)))).decode()
    return {"question_id": qid, "question_content": "Add two numbers.", "starter_code": "",
            "public_test_cases": json.dumps(tests), "private_test_cases": packed, "metadata": "{}"}


def leetcode_problem(qid="lc_1"):
    tests = [{"input": "[1, 2, 3]\n2", "output": "[2, 4, 6]", "testtype": "functional"},
             {"input": "[]\n5", "output": "[]", "testtype": "functional"}]
    return {"question_id": qid, "question_content": "Scale the list.",
            "starter_code": "class Solution:\n    def scale(self, nums: List[int], k: int) -> List[int]:\n        ",
            "public_test_cases": json.dumps(tests[:1]), "private_test_cases": json.dumps(tests[1:]),
            "metadata": json.dumps({"func_name": "scale"})}


STDIN_OK = "a, b = map(int, input().split())\nprint(a + b)"
STDIN_WRONG = "a, b = map(int, input().split())\nprint(a - b)"
LC_OK = "class Solution:\n    def scale(self, nums, k):\n        return [x * k for x in nums]"


def fenced(code, lead="Here is my solution:"):
    return f"{lead}\n```python\n{code}\n```\nDone."


def test_extract_code_takes_last_block():
    reply = "```python\nfirst\n```\ntext\n```python\nsecond\n```"
    assert extract_code(reply) == "second"
    assert extract_code("no code here") == ""
    assert extract_code(None) == ""


def test_prompt_with_and_without_starter_code():
    stdin = build_prompt(stdin_problem())[1]["content"]
    lc = build_prompt(leetcode_problem())[1]["content"]
    assert "Read the inputs from stdin" in stdin and "# YOUR CODE HERE" in stdin
    assert "starter code" in lc and "def scale" in lc
    assert build_prompt(stdin_problem())[0]["role"] == "system"


def test_eval_sample_decodes_compressed_private_tests():
    io = json.loads(eval_sample(stdin_problem())["input_output"])
    assert io["inputs"] == ["2 3\n", "10 -4\n"] and io["fn_name"] is None
    io = json.loads(eval_sample(leetcode_problem())["input_output"])
    assert io["fn_name"] == "scale" and len(io["inputs"]) == 2


def test_grader_stdin_pass_and_fail():
    sample = eval_sample(stdin_problem())
    assert passed(check_correctness(sample, STDIN_OK))
    assert not passed(check_correctness(sample, STDIN_WRONG))


def test_grader_leetcode_style():
    assert passed(check_correctness(eval_sample(leetcode_problem()), LC_OK))


def test_grader_survives_crashing_code():
    assert not passed(check_correctness(eval_sample(stdin_problem()), "raise SystemExit(3)"))


def test_generate_resumes_and_retries_errors(tmp_path):
    problems = [stdin_problem("p1"), stdin_problem("p2")]
    out = tmp_path / "m.jsonl"
    calls = []

    def flaky(messages):
        calls.append(1)
        if len(calls) == 2:
            raise TimeoutError("slow")
        return {"reply": fenced(STDIN_OK), "finish_reason": "stop", "tokens_in": 100, "tokens_out": 50}

    cfg = {"usd_per_mtok_in": 1.0, "usd_per_mtok_out": 2.0}
    generate("m", problems, flaky, out, cfg=cfg, workers=1)
    assert len(calls) == 2
    generate("m", problems, flaky, out, cfg=cfg, workers=1)  # only the errored one is asked again
    assert len(calls) == 3
    latest = latest_by_task([json.loads(line) for line in out.read_text().splitlines()])
    assert all(r["error"] is None for r in latest.values())
    assert latest["p1"]["cost"] == 0.0002  # 100 * 1 + 50 * 2 per million


def test_grade_model_and_rows(tmp_path):
    gen = tmp_path / "m.jsonl"
    recs = [
        {"task_id": "p1", "model": "m", "reply": fenced(STDIN_OK), "finish_reason": "stop", "error": None},
        {"task_id": "p2", "model": "m", "reply": fenced(STDIN_WRONG), "finish_reason": "stop", "error": None},
        {"task_id": "p3", "model": "m", "reply": "I think the answer is 5", "finish_reason": "length",
         "error": None},
        {"task_id": "p4", "model": "m", "reply": None, "error": "RateLimitError: too many"},
    ]
    gen.write_text("\n".join(json.dumps(r) for r in recs))
    samples = {q: eval_sample(stdin_problem(q)) for q in ("p1", "p2", "p3", "p4")}
    graded = grade_model(gen, samples, workers=1)
    assert {t: g["pass"] for t, g in graded.items()} == {"p1": 1, "p2": 0, "p3": 0, "p4": None}
    assert graded["p3"]["no_code"] is True
    rows, errors = to_rows({"m": graded})
    assert [(r["task_id"], r["pass"], r["task_set"], r["trial"]) for r in rows] == \
        [("p1", 1, "e8", 1), ("p2", 0, "e8", 1), ("p3", 0, "e8", 1)]
    assert errors == [{"model": "m", "task_set": "e8", "task_id": "p4", "exception_type": "RateLimitError"}]


def test_model_config_applies_e8_overrides():
    models = {"deepseek-v3.2": {"model_name": "fireworks_ai/x", "usd_per_hour": 64}}
    e8 = {"overrides": {"deepseek-v3.2": {"model_name": "fireworks_ai/other"}}}
    cfg = model_config("deepseek-v3.2", e8, models)
    assert cfg["model_name"] == "fireworks_ai/other" and cfg["usd_per_hour"] == 64


def test_output_columns_match_shared_format():
    assert e8_lcb.COLUMNS == ["model", "task_set", "task_id", "trial", "pass", "tokens_in",
                              "tokens_out", "wall_time", "cost"]
