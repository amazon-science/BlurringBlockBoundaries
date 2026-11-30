# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""LiveCodeBench: problems from `livecodebench/code_generation_lite` `test*.jsonl` files, and a judge.

The paper uses test5.jsonl + test6.jsonl (342 problems, contest dates 2024-09-22 to 2025-04-06).
`stdin` problems are whole programs judged on stdout; `functional` ones complete `starter_code` and
are judged by calling `Solution().<func_name>(*args)`. A problem is solved only if every test passes.
Judging executes model-written code.
"""
import base64
import glob
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor

STDIN, FUNCTIONAL = "stdin", "functional"

_FUNCTIONAL_PRELUDE = (
    "import sys, math, collections, itertools, heapq, bisect, functools, re, string, json\n"
    "from typing import List, Optional, Dict, Tuple, Set, Any\n"
    "from collections import defaultdict, deque, Counter\n"
)

_FUNCTIONAL_RUNNER = '''
import json, sys
sys.setrecursionlimit(100000)
spec = json.loads(sys.stdin.read())
ns = {}
exec(spec["prelude"] + spec["code"], ns)
sol = ns["Solution"]()
fn = getattr(sol, spec["func_name"])
out = []
for args in spec["cases"]:
    out.append(fn(*[__import__("copy").deepcopy(a) for a in args]))
sys.stdout.write("\\x00RESULT\\x00" + json.dumps(out, default=str))
'''


def _rows(dataset_path):
    files = sorted(glob.glob(os.path.join(dataset_path, "test*.jsonl")))
    if not files:
        raise SystemExit(f"no test*.jsonl under {dataset_path}")
    for path in files:
        with open(path) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def _kind(row):
    return FUNCTIONAL if (row.get("starter_code") or "").strip() else STDIN


def load_problems(dataset_path):
    problems = [{
        "id": str(row["question_id"]),
        "title": row.get("question_title") or "",
        "question_content": row["question_content"],
        "starter_code": row.get("starter_code") or "",
        "kind": _kind(row),
    } for row in _rows(dataset_path)]
    return sorted(problems, key=lambda p: p["id"])


def build_prompt(problem):
    header = f"# {problem['title']}\n\n" if problem["title"] else ""
    body = problem["question_content"]
    if problem["kind"] == FUNCTIONAL:
        return (
            "Solve this programming problem in Python 3. Complete the given class, keeping the "
            "signature exactly as provided. Return the whole class in a single ```python code "
            "block — no explanation outside the block. Do not read from stdin or print "
            "anything; return the answer from the method.\n\n"
            f"{header}{body}\n\n"
            f"```python\n{problem['starter_code']}\n```\n"
        )
    return (
        "Solve this competitive programming problem in Python 3. Read the input from standard "
        "input (stdin) and write ONLY the answer to standard output (stdout), matching the "
        "input/output format described. Return one complete, self-contained program in a "
        "single ```python code block — no explanation outside the block.\n\n"
        f"{header}{body}"
    )


def extract_code(text):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def _decode_cases(raw):
    """Test cases are plain JSON or base64(zlib(pickle(json)))."""
    if not raw:
        return []
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))


def _close(a, b, tol=1e-6):
    return a == b or abs(a - b) / max(abs(a), abs(b), 1.0) <= tol


def stdout_matches(got, want):
    """Whitespace-token comparison, numbers within 1e-6 relative."""
    g, w = got.split(), want.split()
    if len(g) != len(w):
        return False
    for a, b in zip(g, w):
        if a == b:
            continue
        try:
            if not _close(float(a), float(b)):
                return False
        except ValueError:
            return False
    return True


def values_match(got, want):
    """Structural comparison; lists and tuples are interchangeable, and `True == 1` as in LCB's harness."""
    if isinstance(got, (list, tuple)) and isinstance(want, (list, tuple)):
        return len(got) == len(want) and all(values_match(x, y) for x, y in zip(got, want))
    if isinstance(got, (int, float)) and isinstance(want, (int, float)):
        return _close(float(got), float(want))
    return got == want


def _run(script, stdin_text, timeout_s):
    """(stdout, status in OK/TLE/RE) of a Python script."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        path = f.name
    try:
        proc = subprocess.run([sys.executable, path], input=stdin_text.encode("utf-8"),
                              capture_output=True, timeout=timeout_s)
        if proc.returncode != 0:
            return "", "RE"
        return proc.stdout.decode("utf-8", errors="replace"), "OK"
    except subprocess.TimeoutExpired:
        return "", "TLE"
    except Exception:
        return "", "RE"
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def judge(solution, prob, timeout_s=10.0):
    """SOLVED, WRONG, TLE, RE, or a SKIP_* status for a problem that cannot be judged."""
    try:
        tests = prob["tests"]
        if not tests:
            return "SKIP_NO_TESTS"
        if prob["kind"] == FUNCTIONAL:
            if not prob["func_name"]:
                return "SKIP_NO_FUNC_NAME"
            try:
                parsed = [([json.loads(line) for line in str(tc["input"]).split("\n") if line.strip()],
                           json.loads(tc["output"])) for tc in tests]
            except Exception:
                return "SKIP_BAD_CASE"
            if not solution.strip():
                return "RE"
            spec = json.dumps({"prelude": _FUNCTIONAL_PRELUDE, "code": solution,
                               "func_name": prob["func_name"], "cases": [a for a, _ in parsed]})
            out, status = _run(_FUNCTIONAL_RUNNER, spec, timeout_s * max(1, len(tests)))
            if status != "OK":
                return status
            marker = "\x00RESULT\x00"
            if marker not in out:
                return "RE"
            try:
                values = json.loads(out.rsplit(marker, 1)[1])
            except Exception:
                return "RE"
            ok = all(values_match(v, want) for v, (_, want) in zip(values, parsed))
            return "SOLVED" if ok and len(values) >= len(parsed) else "WRONG"
        for tc in tests:
            if not solution.strip():
                return "RE"
            got, status = _run(solution, str(tc["input"]), timeout_s)
            if status != "OK":
                return status
            if not stdout_matches(got, str(tc["output"])):
                return "WRONG"
        return "SOLVED"
    except Exception:
        return "SKIP_ERROR"


def score(solutions, dataset_path, parallel=None):
    """{problem id: 1.0 / 0.0}, or None for a problem that could not be judged. `solutions` is {id: code}."""
    probs = {}
    for row in _rows(dataset_path):
        pid = str(row["question_id"])
        if pid in solutions:
            probs[pid] = {
                "kind": _kind(row),
                "func_name": json.loads(row.get("metadata") or "{}").get("func_name"),
                "tests": _decode_cases(row.get("public_test_cases")) + _decode_cases(row.get("private_test_cases")),
            }
    unknown = set(solutions) - set(probs)
    if unknown:
        raise SystemExit(f"livecodebench: {len(unknown)} solution ids are not in {dataset_path}")
    with ThreadPoolExecutor(max_workers=parallel or os.cpu_count() or 4) as ex:
        statuses = dict(zip(probs, ex.map(lambda pid: judge(solutions[pid], probs[pid]), probs)))
    return {pid: None if s.startswith("SKIP_") else float(s == "SOLVED") for pid, s in statuses.items()}
