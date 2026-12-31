#!/usr/bin/env python3

import argparse

import matplotlib.pyplot as plt

# importing plot also selects the non-interactive backend
from plot import count_runs, load, runs_note


def best_per_size(data):
    """data is {np: {size: {halo: time}}}. Return two dicts:
    {np: {size: (time, halo)}} and {size: (time, np, halo)}."""
    per_np, overall = {}, {}
    for np_, sizes in data.items():
        per_np[np_] = {}
        for size, halos in sizes.items():
            time, halo = min((t, h) for h, t in halos.items())
            per_np[np_][size] = time, halo
            if size not in overall or time < overall[size][0]:
                overall[size] = time, np_, halo
    return per_np, dict(sorted(overall.items()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="?", default="results.csv")
    p.add_argument("-o", "--output", default="bench_best.png")
    args = p.parse_args()

    data = load(args.csv)
    if not data:
        raise SystemExit(f"no results in {args.csv}")
    per_np, overall = best_per_size(data)

    runs = count_runs(args.csv)
    print(f"{'size':>8} {'best np':>8} {'best halo':>10} {'usec/step':>10} {'runs':>5}")
    for size, (time, np_, halo) in overall.items():
        print(f"{size:>8} {np_:>8} {halo:>10} {time:>10.3f} {runs[np_, size, halo]:>5}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax_time, ax_speed, ax_halo, ax_np = axes.flat
    base = per_np.get(1, {})  # speedup baseline: 1 process
    for np_, best in per_np.items():
        sizes = sorted(best)
        style = dict(marker="o", label=f"np {np_}")
        (line,) = ax_time.plot(sizes, [best[s][0] for s in sizes], **style)
        common = [s for s in sizes if s in base]  # need a baseline
        ax_speed.plot(
            common,
            [base[s][0] / best[s][0] for s in common],
            color=line.get_color(),
            **style,
        )
        ax_halo.plot(sizes, [best[s][1] for s in sizes], alpha=0.7, **style)

    sizes = list(overall)
    ax_time.plot(
        sizes,
        [overall[s][0] for s in sizes],
        "k*",
        markersize=12,
        linestyle="none",
        label="overall best",
    )
    ax_np.plot(sizes, [overall[s][1] for s in sizes], "ko-")

    ax_time.set(title="Time per step with the best halo", ylabel="usec", yscale="log")
    ax_speed.set(
        title="Speedup compared to np=1 (each at its best halo)", ylabel="speedup"
    )
    ax_speed.axhline(1, color="gray", linestyle="--", linewidth=1)
    ax_halo.set(title="Best halo width", ylabel="halo width")
    ax_np.set(title="Best process count", ylabel="processes")

    # only the values that were measured get a tick
    halos = sorted({h for s in data.values() for hs in s.values() for h in hs})
    for ax, values in ((ax_halo, halos), (ax_np, sorted(data))):
        ax.set_yscale("log", base=2)
        ax.set_yticks(values, [str(v) for v in values])
    all_sizes = sorted({s for best in per_np.values() for s in best})
    for ax in axes.flat:
        ax.set_xlabel("stencil size")
        ax.set_xscale("log")
        ax.set_xticks(all_sizes, [str(s) for s in all_sizes], rotation=45)
        ax.minorticks_off()
        ax.grid(True, alpha=0.3)
    ax_time.legend(fontsize="small")
    if base:
        ax_speed.legend(fontsize="small")
    else:
        ax_speed.text(
            0.5,
            0.5,
            "no np=1 results: run benchmark.py with --np 1 ...",
            ha="center",
            va="center",
            transform=ax_speed.transAxes,
        )
    ax_halo.legend(fontsize="small")

    fig.suptitle(runs_note(runs.values()))
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
