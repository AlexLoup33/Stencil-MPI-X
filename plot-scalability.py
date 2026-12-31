#!/usr/bin/env python3

import argparse
from math import sqrt

import matplotlib.pyplot as plt

# importing plot also selects the non-interactive backend
from plot import count_runs, load, runs_note


def select_times(data, halo):
    """Return {(np, size): time}, at the given halo or else the best one."""
    times = {}
    for np_, sizes in data.items():
        for size, halos in sizes.items():
            if halo is None:
                times[np_, size] = min(halos.values())
            elif halo in halos:
                times[np_, size] = halos[halo]
    return times


def strong_curves(times):
    """Return {size: [(np, speedup), ...]}."""
    curves = {}
    for np_, size in sorted(times):
        if (1, size) in times:
            curves.setdefault(size, []).append((np_, times[1, size] / times[np_, size]))
    return {s: c for s, c in sorted(curves.items()) if len(c) > 1}


def weak_curves(times, tolerance):
    """Return {base size: [(np, size, time), ...]}, keeping the number of
    cells per process within tolerance of the base size."""
    curves = {}
    for base in sorted(size for np_, size in times if np_ == 1):
        points = []
        for np_ in sorted({n for n, _ in times}):
            ideal = base * sqrt(np_)
            close = [
                s for n, s in times if n == np_ and abs(s / ideal - 1) <= tolerance
            ]
            if close:
                size = min(close, key=lambda s: abs(s - ideal))
                points.append((np_, size, times[np_, size]))
        if len(points) > 1:
            curves[base] = points
    return curves


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csv", nargs="?", default="results.csv")
    p.add_argument("-o", "--output", default="bench_scaling.png")
    p.add_argument(
        "--halo", type=int, help="use this halo width (default: best for each point)"
    )
    p.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="allowed relative error on weak scaling sizes",
    )
    args = p.parse_args()

    times = select_times(load(args.csv), args.halo)
    if not any(np_ == 1 for np_, _ in times):
        raise SystemExit("no np=1 results for the baseline")
    strong = strong_curves(times)
    weak = weak_curves(times, args.tolerance)
    nps = sorted({np_ for np_, _ in times})

    fig, ((s_speed, s_eff), (w_time, w_eff)) = plt.subplots(2, 2, figsize=(12, 9))

    for size, points in strong.items():
        xs, speedup = zip(*points)
        s_speed.plot(xs, speedup, "o-", label=f"size {size}")
        s_eff.plot(xs, [s / n for n, s in points], "o-", label=f"size {size}")
    s_speed.plot(nps, nps, "k--", linewidth=1, label="ideal")

    for base, points in weak.items():
        xs = [n for n, _, _ in points]
        label = "sizes " + ", ".join(str(s) for _, s, _ in points)
        t1 = points[0][2]
        w_time.plot(xs, [t for _, _, t in points], "o-", label=label)
        w_eff.plot(xs, [t1 / t for _, _, t in points], "o-", label=label)

    for ax in (s_eff, w_eff):
        ax.axhline(1, color="black", linestyle="--", linewidth=1, label="ideal")
        ax.set_ylabel("efficiency")
        ax.set_ylim(bottom=0)
    s_speed.set(title="Strong scaling: speedup", ylabel="speedup")
    s_eff.set_title("Strong scaling: efficiency")
    w_time.set(title="Weak scaling: time per step", ylabel="usec")
    w_eff.set_title("Weak scaling: efficiency")

    for ax in fig.axes:
        ax.set_xlabel("processes")
        ax.set_xscale("log", base=2)
        ax.set_xticks(nps, [str(n) for n in nps])
        ax.grid(True, alpha=0.3)

    for ax, curves in zip(fig.axes, (strong, strong, weak, weak)):
        if curves:
            ax.legend(fontsize="small")
        else:
            ax.text(
                0.5,
                0.5,
                "no matching results",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
    if not weak:
        print(
            "weak scaling needs sizes N * sqrt(np), e.g. "
            "--np 1 4 16 --sizes 500 1000 2000"
        )

    halo = "best halo" if args.halo is None else f"halo {args.halo}"
    fig.suptitle(f"{halo}, {runs_note(count_runs(args.csv).values())}")
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
