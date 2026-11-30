# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""One evaluation worker: a model on the GPUs in CUDA_VISIBLE_DEVICES, scoring its slice of the docs.

    python -m b3.eval.worker <spec.json>

Launched by `b3.eval.run`, never by hand.
"""
import json
import os
import random
import sys
import zlib

TASKS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tasks")
CODE_SEED = 1234


def task_manager():
    from lm_eval.tasks import TaskManager

    return TaskManager(include_path=TASKS_DIR)


def set_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def problem_seed(problem_id):
    """Each code problem samples under its own seed, so its output does not depend on the worker."""
    return (CODE_SEED * 1_000_003 + zlib.crc32(str(problem_id).encode())) % 2**31


def run_lm_eval(spec):
    import b3.eval.lm_eval_model  # noqa: F401  registers the "b3" model
    from lm_eval import evaluator

    results = evaluator.simple_evaluate(
        model="b3",
        model_args=f"spec={spec['path']}",
        tasks=spec["tasks"],
        batch_size=1,
        log_samples=True,
        samples=spec["samples"],
        task_manager=task_manager(),
    )
    with open(spec["lm_eval_samples"], "w") as f:
        json.dump(results["samples"], f, default=str)


def run_code(spec):
    from b3.config import build_model, load_config
    from b3.eval import evalplus, livecodebench

    benchmark = livecodebench if spec["tasks"] == ["livecodebench"] else evalplus
    with open(spec["problems"]) as f:
        problems = json.load(f)
    model = build_model(load_config(spec["config"]))
    with open(spec["generations"], "w") as out:
        for prob in problems:
            set_seed(problem_seed(prob["id"]))
            gen = model.generate(benchmark.build_prompt(prob), spec["max_new_tokens"])
            out.write(json.dumps({
                "task": spec["tasks"][0],
                "doc_id": prob["id"],
                "solution": benchmark.extract_code(gen.text),
                "num_tokens": gen.num_tokens,
                "num_nfe": gen.num_nfe,
                "elapsed_seconds": gen.elapsed_seconds,
            }) + "\n")
            out.flush()


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        spec = json.load(f)
    (run_code if spec["kind"] == "code" else run_lm_eval)(spec)
