# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""HumanEval+ and MBPP+ through evalplus: prompts, code extraction and scoring.

evalplus reads its datasets from `$XDG_CACHE_HOME/evalplus`. Scoring executes model-written code.
"""
import json
import os
import re

TASKS = ("humaneval_plus", "mbpp_plus")


def _raw(task):
    from evalplus.data import get_human_eval_plus, get_mbpp_plus

    return get_human_eval_plus() if task == "humaneval_plus" else get_mbpp_plus()


def load_problems(task):
    problems = [{"id": tid, "task": task, "prompt": p["prompt"], "entry_point": p["entry_point"]}
                for tid, p in _raw(task).items()]
    return sorted(problems, key=lambda p: p["id"])


def build_prompt(problem):
    spec, entry = problem["prompt"], problem["entry_point"]
    if problem["task"] == "humaneval_plus":
        return (
            "Complete the following Python function. Return the complete function "
            "(signature, body, and any needed imports) in a single ```python code block. "
            f"Keep the name `{entry}` and the given signature.\n\n"
            f"```python\n{spec}\n```"
        )
    # MBPP+ specs carry no signature, so the name has to be stated.
    return (
        f"Write a Python function named `{entry}` that satisfies this specification, "
        "including the example assertions. Return the complete function (with any needed "
        "imports) in a single ```python code block.\n\n"
        f"{spec}"
    )


def extract_code(text):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def score(task, solutions, work_dir):
    """{problem id: 1.0 if base and plus tests pass else 0.0}. `solutions` is {id: code}."""
    from evalplus.evaluate import evaluate
    from evalplus.sanitize import sanitize

    raw = _raw(task)
    if set(solutions) != set(raw):
        raise SystemExit(f"{task}: evalplus scores only the full set; got {len(solutions)}/{len(raw)}")
    os.makedirs(work_dir, exist_ok=True)
    samples = os.path.join(work_dir, f"{task}_to_eval.jsonl")
    results = samples.replace(".jsonl", "_eval_results.json")
    if os.path.exists(results):
        # evalplus silently reuses an existing results file.
        os.rename(results, results + ".prev")
    with open(samples, "w") as f:
        for tid, code in solutions.items():
            f.write(json.dumps({"task_id": tid, "solution": sanitize(code, entrypoint=raw[tid]["entry_point"])})
                    + "\n")
    evaluate(dataset="humaneval" if task == "humaneval_plus" else "mbpp", samples=samples,
             i_just_wanna_run=False)
    with open(results) as f:
        ev = json.load(f)["eval"]
    return {tid: float(bool(s) and s[0].get("base_status") == "pass" and s[0].get("plus_status") == "pass")
            for tid, s in ev.items()}
