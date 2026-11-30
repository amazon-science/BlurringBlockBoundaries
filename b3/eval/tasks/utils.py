# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import re
import threading


def math_verify_correct(completion: str, gold: str) -> bool:
    from math_verify import parse, verify

    # math-verify's timeout is signal.alarm, which only works on the main thread.
    t = 5 if threading.current_thread() is threading.main_thread() else None
    return bool(verify(parse(f"${gold}$", parsing_timeout=t), parse(completion, parsing_timeout=t),
                       timeout_seconds=t))


def process_results_math(doc, results):
    return {"exact_match": 1.0 if math_verify_correct(results[0], str(doc["answer"])) else 0.0}


def process_results_aime(doc, results):
    r"""lm-eval's AIME scorer, retried as an integer match on a miss: `\boxed{016}` for gold 16, or a
    `boxed{16}` that lost its backslash."""
    from lm_eval.tasks.aime.utils import last_boxed_only_string, remove_boxed
    from lm_eval.tasks.aime.utils import process_results as builtin

    res = builtin(doc, results)
    if res.get("exact_match") == 1:
        return res
    gold = _pure_int(str(doc[next(k for k in doc if k.lower() == "answer")]))
    boxed = last_boxed_only_string(results[0])
    pred = None
    if boxed is not None:
        try:
            pred = _pure_int(remove_boxed(boxed))
        except (AssertionError, IndexError):
            pred = None
    if pred is None:
        pred = _pure_int(_last_boxed_loose(results[0]))
    if gold is not None and pred is not None and pred == gold:
        res["exact_match"] = 1
    return res


def _pure_int(s):
    if s is None:
        return None
    s = s.strip().replace(",", "")
    return int(s) if re.fullmatch(r"[+-]?\d+", s) else None


def _last_boxed_loose(text):
    """Content of the last `boxed{...}`, with or without its backslash; None if unbalanced."""
    m = None
    for m in re.finditer(r"\bboxed", text):
        pass
    if m is None:
        return None
    i = text.find("{", m.start())
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    return None
