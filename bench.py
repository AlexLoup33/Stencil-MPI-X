#!/usr/bin/env python3

import csv
import subprocess
from pathlib import Path

stencil_sizes: list[int] = [30, 50, 100]
nb_iters = 3
results: dict[int, list[dict]] = {}
CSV_OUTPUT = Path("saves/stencil_results.csv")

print("benching...")
for stencil_size in stencil_sizes:
	print(f"stencil {stencil_size}: starting...")
	for i in range(nb_iters):
		try:
			proc = subprocess.run(
				["./stencil", str(stencil_size)],
				capture_output=True,
				text=True,
				check=True,
			)
			time_str, gflops_str = proc.stdout.strip().split(";")
			results.setdefault(stencil_size, []).append({
				"size": stencil_size,
				"time": float(time_str),
				"gflops": float(gflops_str),
			})
			print(f"stencil {stencil_size}: iteration #{i} done")
		except FileNotFoundError:
			print("Could not find the './stencil' program.")
			break
		except subprocess.CalledProcessError as e:
			print(f"stencil {stencil_size} failed (exit {e.returncode}): {e.stderr.strip()}")
		except ValueError:
			print(f"stencil {stencil_size}: unexpected output: {proc.stdout!r}")
	print(f"stencil {stencil_size}: done")

# Flatten {size: [run, run, ...]} into a single list of rows
rows = [run for runs in results.values() for run in runs]

print("\n\nresults:")
print(f"{'size':<10} {'time':<10} {'gflops':<10}")
for row in rows:
	print(f"{row['size']:<10} {row['time']:<10} {row['gflops']:<10}")

CSV_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
with open(CSV_OUTPUT, "w", newline="") as f:
	writer = csv.DictWriter(f, fieldnames=["size", "time", "gflops"])
	writer.writeheader()
	writer.writerows(rows)

print(f"Results written to {CSV_OUTPUT}")
