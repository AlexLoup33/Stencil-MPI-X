#!/usr/bin/env python3
"""Plot the CSV written by benchmark.py (one figure per process count,
or a single one with --merge)."""
import argparse
import csv
from collections import Counter, defaultdict
from statistics import median

import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt


def load(path):
    """Return {np: {size: {halo: median time per step in usec}}}."""
    samples = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = int(r["np"]), int(r["size"]), int(r["halo"])
            samples[key].append(float(r["time_usec"]) / max(int(r["steps"]), 1))
    data = defaultdict(lambda: defaultdict(dict))
    for (np_, size, halo), values in sorted(samples.items()):
        data[np_][size][halo] = median(values)
    return data


def count_runs(path):
    """Return {(np, size, halo): number of runs in the CSV}."""
    with open(path, newline="") as f:
        return Counter((int(r["np"]), int(r["size"]), int(r["halo"]))
                       for r in csv.DictReader(f))


def runs_note(counts):
    """Describe how many runs are behind each plotted median."""
    low, high = min(counts), max(counts)
    n = str(low) if low == high else f"{low} to {high}"
    return f"{n} run{'s' if high > 1 else ''} per parameter combination"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", nargs="?", default="results.csv")
    p.add_argument("-o", "--prefix", default="bench")
    p.add_argument("--merge", action="store_true",
                   help="put all process counts in a single figure")
    args = p.parse_args()

    data = load(args.csv)
    if not data:
        raise SystemExit(f"no results in {args.csv}")

    runs = count_runs(args.csv)
    if args.merge:
        plot(data, f"All process counts, {runs_note(runs.values())}",
             f"{args.prefix}_all.png")
    else:
        for np_, sizes in data.items():
            note = runs_note([n for key, n in runs.items() if key[0] == np_])
            plot({np_: sizes}, f"{np_} processes, {note}",
                 f"{args.prefix}_np{np_}.png")


def plot(data, title, name):
    """Draw every (np, size) curve of data in one figure and save it."""
    fig, (ax_time, ax_speed) = plt.subplots(1, 2, figsize=(11, 4.5))
    # one color per curve; line style and marker still tell the process count
    n_curves = sum(len(sizes) for sizes in data.values())
    if n_curves <= 10:
        colors = plt.get_cmap("tab10").colors
    elif n_curves <= 20:
        colors = plt.get_cmap("tab20").colors
    else:  # evenly spread over a continuous map
        colors = [plt.get_cmap("turbo")(i / (n_curves - 1))
                  for i in range(n_curves)]
    colors = iter(colors)
    styles = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "D")]
    for i, (np_, sizes) in enumerate(data.items()):
        line, marker = styles[i % len(styles)]
        for size, halos in sizes.items():
            label = f"size {size}"
            if len(data) > 1:
                label += f", np {np_}"
            style = dict(color=next(colors),
                         linestyle=line, marker=marker, label=label)
            xs = list(halos)
            ax_time.plot(xs, [halos[h] for h in xs], **style)
            base = halos.get(1)  # speedup needs the halo=1 measurement
            if base:
                ax_speed.plot(xs, [base / halos[h] for h in xs], **style)

    ax_time.set(title="Time per step", ylabel="usec (median)", yscale="log")
    ax_speed.set(title="Speedup relative to halo 1", ylabel="speedup")
    ax_speed.axhline(1, color="gray", linestyle="--", linewidth=1)
    all_halos = sorted({h for sizes in data.values()
                        for halos in sizes.values() for h in halos})
    for ax in (ax_time, ax_speed):
        ax.set_xlabel("halo width")
        ax.set_xscale("log", base=2)
        ax.set_xticks(all_halos, [str(h) for h in all_halos])
        ax.grid(True, alpha=0.3)
    ax_time.legend(fontsize="small")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(name, dpi=150)
    plt.close(fig)
    print(f"wrote {name}")


if __name__ == "__main__":
    main()
