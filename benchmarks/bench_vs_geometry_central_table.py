"""Prints the median of each stage's times, per program, and the ratios to
mogeometry's (benchmarks/bench_vs_geometry_central.sh).

Usage: bench_vs_geometry_central_table.py times.tsv program...
"""

import statistics
import sys


def main():
    log, programs = sys.argv[1], sys.argv[2:]
    times = {}
    order = []
    for line in open(log):
        program, input_, stage, ms = line.rstrip("\n").split("\t")
        key = (input_, stage)
        if key not in order:
            order.append(key)
        times.setdefault(key, {}).setdefault(program, []).append(float(ms))
    others = [p for p in programs if p != "mogeometry"]
    head = f"{'input':<16} {'stage':<26}" + "".join(f"{p:>16}" for p in programs)
    head += "".join(f"{p + ' / mog':>22}" for p in others)
    print("median milliseconds (ratio > 1: mogeometry faster)")
    print(head)
    for input_, stage in order:
        med = {p: statistics.median(v) for p, v in times[(input_, stage)].items()}
        line = f"{input_:<16} {stage:<26}"
        line += "".join(f"{med[p]:>16.1f}" if p in med else f"{'-':>16}" for p in programs)
        for p in others:
            if p in med and med.get("mogeometry", 0) > 0:
                line += f"{med[p] / med['mogeometry']:>22.2f}"
            else:
                line += f"{'-':>22}"
        print(line)


if __name__ == "__main__":
    main()
