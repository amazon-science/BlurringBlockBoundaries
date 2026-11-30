# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0 AND Apache-2.0
# Derived from google-deepmind/bbeh (Apache-2.0); modified. See THIRD_PARTY_NOTICES.md.
"""BIG-Bench Extra Hard grader, ported from bbeh `evaluate.py`."""

BBEH_TASKS = (
    "boardgame qa",
    "boolean expressions",
    "buggy tables",
    "causal understanding",
    "disambiguation qa",
    "dyck languages",
    "geometric shapes",
    "hyperbaton",
    "linguini",
    "movie recommendation",
    "multistep arithmetic",
    "nycc",
    "object counting",
    "object properties",
    "sarc triples",
    "shuffled objects",
    "spatial reasoning",
    "sportqa",
    "temporal sequence",
    "time arithmetic",
    "web of lies",
    "word sorting",
    "zebra puzzles",
)

ANSWER_PREFIXES = (
    "The answer is:",
    "The final answer is ",
    "The final answer is: ",
    "The answer is ",
)


def slug(task: str) -> str:
    return task.replace(" ", "_")


def strip_latex(response: str) -> str:
    if response.startswith("$") and response.endswith("$"):
        response = response[1:-1]
    if "boxed{" in response and response.endswith("}"):
        response = response[0:-1].split("boxed{")[1]
    if "text{" in response and response.endswith("}"):
        response = response[0:-1].split("text{")[1]
    if "texttt{" in response and response.endswith("}"):
        response = response[0:-1].split("texttt{")[1]
    return response


def extract_answer(sample: str) -> str:
    answer = sample
    for answer_prefix in ANSWER_PREFIXES:
        if answer_prefix in answer:
            answer = answer.split(answer_prefix)[-1].strip()
    if answer.endswith("."):
        answer = answer[:-1]
    return strip_latex(answer)


def fuzzy_match(prediction: str, reference: str) -> bool:
    if prediction == reference:
        return True

    if len(prediction) == 3 and prediction[0] == "(" and prediction[-1] == ")":
        return prediction[1] == reference
    if len(reference) == 3 and reference[0] == "(" and reference[-1] == ")":
        return reference[1] == prediction

    try:
        if float(prediction) == float(reference):
            return True
    except ValueError:
        pass

    if prediction.replace("'", "") == reference.replace("'", ""):
        return True

    if f"[{reference}]" == prediction or f"[{prediction}]" == reference:
        return True

    if prediction.endswith("?") and prediction[:-1] == reference:
        return True

    return False


def preprocess_sample(sample: str) -> str:
    prediction = extract_answer(sample.strip()).lower()
    prediction = prediction.replace(", ", ",").replace("**", "")
    prediction = prediction.split("\n")[0]
    prediction = prediction[0:-1] if prediction.endswith(".") else prediction
    return prediction


def preprocess_reference(reference: str) -> str:
    reference = reference.strip().lower()
    reference = reference.replace(", ", ",")
    return reference


def evaluate_correctness(sample: str, reference: str) -> bool:
    return fuzzy_match(preprocess_sample(sample), preprocess_reference(reference))


def has_answer_marker(sample: str) -> bool:
    return any(p in sample for p in ANSWER_PREFIXES)


def process_results(doc, results):
    sample = results[0]
    return {
        "exact_match": float(evaluate_correctness(sample, doc["target"])),
        "answer_found": float(has_answer_marker(sample)),
    }


def adjusted_harmonic_mean(accuracies_percent) -> float:
    """The published BBEH score: harmonic mean of per-task accuracy in percent, each plus 1."""
    vals = [a + 1.0 for a in accuracies_percent]
    if not vals:
        raise ValueError("no per-task accuracies given")
    return len(vals) / sum(1.0 / v for v in vals)


def _make_filter(task_name):
    def _filter(dataset):
        return dataset.filter(lambda d: d["task"] == task_name)

    _filter.__name__ = f"filter_{slug(task_name)}"
    return _filter


# The subtask yamls reference these by name.
for _task in BBEH_TASKS:
    globals()[f"filter_{slug(_task)}"] = _make_filter(_task)
