# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Per-doc records to the paper's numbers: accuracy, tokens per second (TPS) and tokens per forward (TPF).

TPS and TPF are per-doc ratios averaged over docs. BBEH reports the adjusted harmonic mean over its
23 subtasks.
"""
import glob
import json
import os

from b3.eval.tasks.bbeh_utils import adjusted_harmonic_mean

# lm-eval sample rows: (metric key, filter) of the reported number.
METRIC = {
    "gsm8k_cot": ("exact_match", "flexible-extract"),
    "ifeval": ("inst_level_loose_acc", "none"),
}
DEFAULT_METRIC = ("exact_match", "none")

BENCHMARKS = {
    "gsm8k_cot": "GSM8K",
    "math500": "MATH500",
    "aime26": "AIME26",
    "omni_math": "Omni-MATH",
    "gpqa_diamond": "GPQA-D",
    "ifeval": "IFEval",
    "humaneval_plus": "HumanEval+",
    "mbpp_plus": "MBPP+",
    "bbeh": "BBEH",
    "livecodebench": "LCB",
}


def docs_from_lm_eval(samples, generations):
    """Join lm-eval's scored sample rows with the per-doc generation records."""
    scores = {}
    for task, rows in samples.items():
        key, filt = METRIC.get(task, DEFAULT_METRIC)
        for s in rows:
            if s.get("filter", "none") == filt and key in s:
                scores[(task, s["doc_id"])] = s[key]
    return [dict(g, score=scores[(g["task"], g["doc_id"])]) for g in generations]


def load_docs(cell_dir):
    """Every doc record under a cell, shards included."""
    docs = []
    for path in sorted(glob.glob(os.path.join(cell_dir, "**", "docs.jsonl"), recursive=True)):
        with open(path) as f:
            docs += [json.loads(line) for line in f if line.strip()]
    return docs


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def stats(docs):
    """Accuracy, TPS and TPF over one task's docs. A list score (IFEval) contributes each element."""
    flat = []
    for d in docs:
        s = d["score"]
        if isinstance(s, list):
            flat += [float(v) for v in s]
        elif s is not None:
            flat.append(float(s))
    return {
        "n": len(docs),
        "accuracy": 100 * _mean(flat) if flat else None,
        "tps": _mean([d["num_tokens"] / d["elapsed_seconds"] for d in docs
                      if d["num_tokens"] and d["elapsed_seconds"]]),
        "tpf": _mean([d["num_tokens"] / d["num_nfe"] for d in docs if d["num_nfe"]]),
    }


def benchmark(docs, name):
    """The paper's row for benchmark `name` from the docs of its cell."""
    row = stats(docs)
    if name == "bbeh" and docs:
        tasks = sorted({d["task"] for d in docs})
        row["accuracy"] = adjusted_harmonic_mean(
            [stats([d for d in docs if d["task"] == t])["accuracy"] for t in tasks])
    return row
