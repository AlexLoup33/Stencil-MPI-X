#!/usr/bin/env python3
"""Benchmark strong or weak scaling of stencil_mpi.

strong: the grid stays at --size for every process count
weak:   the grid is --size * sqrt(np), so cells per process stay constant

Needs benchmark.py in the same directory; plot the CSV with plot_scaling.py.
"""

import argparse
import csv
import shlex
import sys
from math import sqrt

from bench import FIELDS, run_once


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("mode", choices=["strong", "weak"])
    p.add_argument(
        "--size",
        type=int,
        help="grid size (weak: size for 1 process)\n"
        "default: 300 for strong, 100 for weak",
    )
    p.add_argument(
        "--np", type=int, nargs="+", help="default: 1 2 4 6 8 12 (strong), 1 4 9 (weak)"
    )
    p.add_argument("--halos", type=int, nargs="+", default=[1])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--timeout", type=float, default=1800, help="seconds per run")
    p.add_argument("--exe", default="./stencil_mpi")
    p.add_argument("--mpirun", default="mpirun")
    p.add_argument("--mpirun-args", default="")
    p.add_argument("-o", "--output", help="default: strong.csv or weak.csv")
    p.add_argument("--cremi", action="store_true")
    args = p.parse_args()

    weak = args.mode == "weak"
    base = args.size or (100 if weak else 300)
    nps = args.np or ([1, 4, 9] if weak else [1, 2, 4, 6, 8, 12])
    nps = sorted(set(nps) | {1})  # 1 process is the baseline
    output = args.output or f"{args.mode}.csv"

    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for np_ in nps:
            size = round(base * sqrt(np_)) if weak else base
            for halo in args.halos:
                cmd = [
                    args.mpirun,
                    *shlex.split(args.mpirun_args),
                    *(["--mca", "btl", "self,sm"] if args.cremi else []),
                    "-n",
                    str(np_),
                    args.exe,
                    str(size),
                    str(halo),
                ]
                for run in range(args.repeats):
                    label = f"np={np_} size={size} halo={halo} run={run}"
                    print(label + ": ", end="", flush=True)

                    try:
                        steps, usec = run_once(cmd, args.timeout)
                    except RuntimeError as e:
                        print(f"{label}: skipped ({e})", flush=True)
                        break
                    writer.writerow(
                        dict(zip(FIELDS, [np_, size, halo, run, steps, usec]))
                    )
                    f.flush()
                    print(
                        f" {usec / 1e6:.3f} s, {steps} steps, "
                        f"{usec / max(steps, 1):.2f} usec/step",
                        flush=True,
                    )
    print(f"wrote {output}; plot it with: python3 plot_scaling.py {output}")


if __name__ == "__main__":
    main()
