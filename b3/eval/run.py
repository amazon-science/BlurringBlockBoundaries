# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Run one benchmark for one config.

    python -m b3.eval.run --config configs/gemma_b3.yaml --task gsm8k_cot --output_dir runs/gemma_b3/gsm8k_cot

Docs are split round-robin over `eval_args.num_instances` workers of `gpus_per_instance` GPUs each.
`--shard I/N` runs every N-th doc of an lm-eval task, for spreading one benchmark over N machines;
put the N output dirs under one cell dir and `b3.eval.summarize` pools them.

Gemma samples tokens, so its lm-eval numbers depend on which docs share a worker, in which order:
the paper's layout is in the README.
"""
import argparse
import json
import os
import subprocess
import sys

from b3.config import load_config
from b3.eval import evalplus, livecodebench, report

CODE_TASKS = (*evalplus.TASKS, "livecodebench")


def parse_shard(text):
    if not text:
        return None
    index, count = (int(v) for v in text.split("/"))
    if not 0 <= index < count:
        raise SystemExit(f"--shard wants I/N with 0 <= I < N, got {text}")
    return index, count


def launch(specs, gpus_per_instance, output_dir):
    procs = []
    for i, spec in enumerate(specs):
        worker_dir = os.path.join(output_dir, f"worker_{i}")
        os.makedirs(worker_dir, exist_ok=True)
        spec["path"] = os.path.join(worker_dir, "spec.json")
        with open(spec["path"], "w") as f:
            json.dump(spec, f)
        gpus = ",".join(str(g) for g in range(i * gpus_per_instance, (i + 1) * gpus_per_instance))
        log = open(os.path.join(worker_dir, "worker.log"), "w")
        procs.append((i, log, subprocess.Popen(
            [sys.executable, "-m", "b3.eval.worker", spec["path"]], stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": gpus},
        )))
    failed = []
    for i, log, proc in procs:
        if proc.wait() != 0:
            failed.append(i)
        log.close()
    if failed:
        raise SystemExit(f"workers {failed} failed; see {output_dir}/worker_*/worker.log")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def run_code(task, config_path, eval_args, args):
    if task == "livecodebench":
        problems = livecodebench.load_problems(args.lcb_path)
    else:
        problems = evalplus.load_problems(task)
    problems = problems[:args.limit] if args.limit else problems

    n = eval_args["num_instances"]
    specs = []
    for i in range(min(n, len(problems))):
        worker_dir = os.path.join(args.output_dir, f"worker_{i}")
        os.makedirs(worker_dir, exist_ok=True)
        problems_file = os.path.join(worker_dir, "problems.json")
        with open(problems_file, "w") as f:
            json.dump(problems[i::n], f)
        specs.append({"kind": "code", "tasks": [task], "config": config_path, "problems": problems_file,
                      "max_new_tokens": eval_args["max_new_tokens"],
                      "generations": os.path.join(worker_dir, "generations.jsonl")})
    launch(specs, eval_args["gpus_per_instance"], args.output_dir)

    docs = [g for spec in specs for g in read_jsonl(spec["generations"])]
    solutions = {d["doc_id"]: d.pop("solution") for d in docs}
    if task == "livecodebench":
        scores = livecodebench.score(solutions, args.lcb_path)
    elif args.limit:
        scores = dict.fromkeys(solutions)
    else:
        scores = evalplus.score(task, solutions, os.path.join(args.output_dir, "evalplus"))
    with open(os.path.join(args.output_dir, "solutions.json"), "w") as f:
        json.dump(solutions, f)
    skipped = sum(v is None for v in scores.values())
    if skipped and task == "livecodebench":
        print(f"livecodebench: {skipped} problems could not be judged and are left out of pass@1")
    return [dict(d, score=scores[d["doc_id"]]) for d in docs]


def run_lm_eval(tasks, config_path, eval_args, args):
    from b3.eval.worker import task_manager

    leaves = task_manager().load(tasks)["tasks"]
    pools = {}
    for name, task in leaves.items():
        n = len(task.eval_docs)
        n = min(n, args.limit) if args.limit else n
        pools[name] = list(range(n))
    shard = parse_shard(args.shard)
    if shard:
        pools = {t: p[shard[0]::shard[1]] for t, p in pools.items()}
    # lm-eval scores a task in full when its sample list is empty, so no worker may lack a task.
    if not all(pools.values()):
        raise SystemExit("some task has no docs in this shard; lower N")
    workers = min(eval_args["num_instances"], min(len(p) for p in pools.values()))
    samples = [{} for _ in range(workers)]
    for name, pool in pools.items():
        for k, idx in enumerate(pool):
            samples[k % workers].setdefault(name, []).append(idx)

    specs = []
    for i in range(workers):
        worker_dir = os.path.join(args.output_dir, f"worker_{i}")
        specs.append({"kind": "lm_eval", "tasks": tasks, "config": config_path, "samples": samples[i],
                      "max_new_tokens": eval_args["max_new_tokens"],
                      "generations": os.path.join(worker_dir, "generations.jsonl"),
                      "lm_eval_samples": os.path.join(worker_dir, "lm_eval_samples.json")})
    launch(specs, eval_args["gpus_per_instance"], args.output_dir)

    docs = []
    for spec in specs:
        with open(spec["lm_eval_samples"]) as f:
            docs += report.docs_from_lm_eval(json.load(f), read_jsonl(spec["generations"]))
    return docs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--task", required=True, help=f"one of {', '.join(report.BENCHMARKS)}")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N docs of each task")
    ap.add_argument("--shard", default=None, metavar="I/N")
    ap.add_argument("--lcb_path", default="data/livecodebench", help="dir of LiveCodeBench test*.jsonl")
    args = ap.parse_args()

    config = load_config(args.config)
    eval_args = config["eval_args"]
    os.makedirs(args.output_dir, exist_ok=True)
    if args.task in CODE_TASKS:
        if args.shard:
            raise SystemExit("--shard applies to lm-eval tasks only")
        docs = run_code(args.task, args.config, eval_args, args)
    else:
        docs = run_lm_eval(args.task.split(","), args.config, eval_args, args)

    with open(os.path.join(args.output_dir, "docs.jsonl"), "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    tasks = sorted({d["task"] for d in docs})
    results = {t: report.stats([d for d in docs if d["task"] == t]) for t in tasks}
    if args.task in report.BENCHMARKS and not args.shard:
        results[args.task] = report.benchmark(docs, args.task)
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    for t, r in results.items():
        print(f"{t:32} n={r['n']:<5} acc={r['accuracy']} tps={r['tps']} tpf={r['tpf']}")


if __name__ == "__main__":
    main()
