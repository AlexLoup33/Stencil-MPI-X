#!/usr/bin/env python3
"""Run stencil_mpi over several grid sizes, halo widths and process counts."""

import argparse
import csv
import os
import re
import shlex
import signal
import subprocess
import sys

FIELDS = ["np", "size", "halo", "run", "steps", "time_usec"]


def run_once(cmd, timeout):
    """Return (steps, time_usec), or raise RuntimeError."""
    # own process group, so that a timeout can kill the launcher and its ranks
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except BaseException as e:  # also clean up on Ctrl-C
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        if isinstance(e, subprocess.TimeoutExpired):
            raise RuntimeError(f"timeout after {timeout} s")
        raise

    # the values line that follows the CSV header
    result = re.search(
        r"^stencil_size_x;stencil_size_y;halo_size;nb_procs;steps;time;Gflops\n"
        r"\d+;\d+;\d+;\d+;(\d+);([^;]+);",
        out,
        re.M,
    )
    if proc.returncode != 0 or not result:
        # keep the meaningful lines: Open MPI frames its errors with dashes
        lines = [l.strip() for l in err.splitlines() if l.strip(" -")]
        reason = " | ".join(lines[:6]) or "no CSV line in the output"
        raise RuntimeError(f"exit code {proc.returncode}: {reason}")
    return int(result.group(1)), float(result.group(2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", default="./stencil_mpi")
    p.add_argument("--sizes", type=int, nargs="+", default=[100, 200, 400])
    p.add_argument("--halos", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--np", type=int, nargs="+", default=[4])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--timeout", type=float, default=600, help="seconds per run")
    p.add_argument("--mpirun", default="mpirun")
    p.add_argument("--mpirun-args", default="", help='e.g. "--bind-to core"')
    p.add_argument("-o", "--output", default="results.csv")
    p.add_argument("--cremi", action="store_true")
    args = p.parse_args()

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for np_ in args.np:
            for size in args.sizes:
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
                            break  # the other repeats would fail too
                        writer.writerow(
                            dict(zip(FIELDS, [np_, size, halo, run, steps, usec]))
                        )
                        f.flush()  # keep results if interrupted
                        print(f"{label}: {usec / 1e6:.3f} s, {steps} steps", flush=True)


if __name__ == "__main__":
    main()
