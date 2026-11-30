# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Print the main results table from run dirs laid out as `<runs>/<config name>/<benchmark>/`.

    python -m b3.eval.summarize --runs runs
"""
import argparse
import os

from b3.eval import report

PAIRS = (("gemma_base", "gemma_b3"), ("llada_flash_base", "llada_flash_b3"),
         ("llada_mini_base", "llada_mini_b3"))


def _fmt(v, digits):
    return "—" if v is None else f"{v:.{digits}f}"


def _delta(base, ours, relative):
    if base is None or ours is None:
        return "—"
    return f"{100 * (ours - base) / base:+.1f}" if relative else f"{ours - base:+.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--pairs", nargs="*", default=[f"{b}:{o}" for b, o in PAIRS],
                    help="base:ours config names")
    args = ap.parse_args()

    for pair in args.pairs:
        base, ours = pair.split(":")
        print(f"\n{base} vs {ours}\n")
        print("| Benchmark | n | TPS base | TPS ours | Δ% | TPF base | TPF ours | Δ% | Acc base | Acc ours | Δpp |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        cols = {k: [] for k in ("tps_b", "tps_o", "tpf_b", "tpf_o", "acc_b", "acc_o")}
        for name, label in report.BENCHMARKS.items():
            b = report.benchmark(report.load_docs(os.path.join(args.runs, base, name)), name)
            o = report.benchmark(report.load_docs(os.path.join(args.runs, ours, name)), name)
            for key, row in (("b", b), ("o", o)):
                cols["tps_" + key].append(row["tps"])
                cols["tpf_" + key].append(row["tpf"])
                cols["acc_" + key].append(row["accuracy"])
            print(f"| {label} | {b['n'] or o['n']} | {_fmt(b['tps'], 1)} | {_fmt(o['tps'], 1)} | "
                  f"{_delta(b['tps'], o['tps'], True)} | {_fmt(b['tpf'], 2)} | {_fmt(o['tpf'], 2)} | "
                  f"{_delta(b['tpf'], o['tpf'], True)} | {_fmt(b['accuracy'], 2)} | "
                  f"{_fmt(o['accuracy'], 2)} | {_delta(b['accuracy'], o['accuracy'], False)} |")
        avg = {k: (sum(v) / len(v) if None not in v else None) for k, v in cols.items()}
        print(f"| Average | | {_fmt(avg['tps_b'], 1)} | {_fmt(avg['tps_o'], 1)} | "
              f"{_delta(avg['tps_b'], avg['tps_o'], True)} | {_fmt(avg['tpf_b'], 2)} | "
              f"{_fmt(avg['tpf_o'], 2)} | {_delta(avg['tpf_b'], avg['tpf_o'], True)} | "
              f"{_fmt(avg['acc_b'], 2)} | {_fmt(avg['acc_o'], 2)} | {_delta(avg['acc_b'], avg['acc_o'], False)} |")


if __name__ == "__main__":
    main()
