#!/usr/bin/env python3
"""
lasso_progress.py
-----------------
How far along each sim_lasso.py task actually is.

Two things make the obvious answer wrong.

1. ``wc -l`` does not count rows. The CSVs store the raw t-test p-values as
   numpy array reprs, which contain embedded newlines, so one logical row
   spans several physical lines. Rows are counted here the way resume_csv
   counts them: with the csv module, keeping only rows of the header's width.

2. The fraction of rows done is not the fraction of work done. The grid runs
   n from 5,000 to 100,000 and the cost of a replicate grows roughly as n^2,
   so the n=100,000 block alone is about three quarters of the total. A task
   showing 96% of its rows can be at 84% of its work -- and the remaining
   rows are the expensive ones.

The cost model below is an estimate, calibrated by timing replicates: the n^2
term is solid, the p term is mild (about +50% from p=10 to p=100) and matters
little. Treat the percentages as good to a few points, not exact.

Usage
-----
    python lasso_progress.py                       # alpha=0.01, sim/lasso/data
    python lasso_progress.py --alpha 0.05
    python lasso_progress.py --dir /path/to/data --elapsed 72
"""

import argparse
import csv
import glob
import os
import re
import sys

N_SIMS = 300
N_LIST = [5000, 10000, 20000, 50000, 100000]

# Mirrors sim_lasso.sim_config(). Duplicated on purpose: this script is meant
# to run on a login node without importing knnvs and therefore faiss. Keep in
# sync if the grid there changes.
P_LOW = [3, 10, 20, 25]
P_MODERATE = [5, 10, 20, 50]
P_LARGE = [10, 25, 50, 100]

# Relative cost of one replicate at dimension p, measured at n=10,000 and
# normalised to p=10. Nearly flat next to the n^2 term.
P_FACTOR = {3: 0.80, 5: 0.81, 10: 0.83, 20: 0.88, 25: 0.91, 50: 1.00, 100: 1.24}

HEADER_WIDTH = 18          # SCENARIO..SEL_LAS, as sim_lasso.py writes it now


def p_list(scenario):
    if 4 <= scenario < 8:
        return P_MODERATE
    if scenario < 4:
        return P_LOW
    return P_LARGE


def rep_cost(n, p):
    return (n / 5000.0) ** 2 * P_FACTOR[p]


def count_rows(path):
    """-> (valid rows, header width, duplicate replicates).

    Rows are counted as resume_csv counts them, so the number here is the one
    that decides where a resumed run picks up.

    Duplicates are counted because they are the signature of two processes
    having appended to the same file: submitting the array again while some
    of its tasks are still running starts a second copy of each, both of
    which read the same row count, both open in append mode, and both write
    the same replicates. That not only repeats rows, it decouples the row
    count from the real position in the grid, so every later resume silently
    skips or redoes whole cells. Any non-zero count here means the file can no
    longer be trusted and that scenario has to be rerun from scratch.
    """
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return 0, 0, 0
    width = len(rows[0])
    data = [r for r in rows[1:] if len(r) == width]
    # (N, P, replicate index) identifies a replicate uniquely
    keys = [(r[3], r[4], r[1]) for r in data]
    return len(data), width, len(keys) - len(set(keys))


def position(scenario, rows):
    """-> (combo index, replicate within it, (n, p) of that combo)."""
    combos = [(n, p) for n in N_LIST for p in p_list(scenario)]
    idx, rep = divmod(rows, N_SIMS)
    if idx >= len(combos):
        return len(combos), 0, None
    return idx, rep, combos[idx]


def work_fraction(scenario, rows):
    combos = [(n, p) for n in N_LIST for p in p_list(scenario)]
    total = sum(rep_cost(n, p) * N_SIMS for n, p in combos)
    idx, rep, _ = position(scenario, rows)
    done = sum(rep_cost(n, p) * N_SIMS for n, p in combos[:idx])
    if idx < len(combos):
        n, p = combos[idx]
        done += rep_cost(n, p) * rep
    return done / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="sim/lasso/data")
    ap.add_argument("--alpha", default="0.01")
    ap.add_argument("--elapsed", type=float, default=None,
                    help="hours this submission has run, to project what is left")
    args = ap.parse_args()

    pattern = os.path.join(args.dir, "lasso_scenario_*_%s.csv" % args.alpha)
    paths = sorted(glob.glob(pattern),
                   key=lambda q: int(re.search(r"scenario_(\d+)_", q).group(1)))
    if not paths:
        print("no hay ficheros que encajen con %s" % pattern, file=sys.stderr)
        return 1

    print("%-4s %-7s %-8s %-10s %-14s %s"
          % ("esc", "filas", "% filas", "% trabajo", "celda actual", "quedan"))
    fracs = []
    bad = []
    warnings = []
    for path in paths:
        sc = int(re.search(r"scenario_(\d+)_", path).group(1))
        rows, width, dups = count_rows(path)
        if width != HEADER_WIDTH:
            warnings.append("esc %d: cabecera de %d columnas, esperaba %d. Es un "
                            "fichero de una version anterior del script."
                            % (sc, width, HEADER_WIDTH))
        if dups:
            bad.append(sc)
            warnings.append("esc %d: %d replicas DUPLICADAS. Dos procesos han "
                            "escrito en este fichero -- normalmente, por relanzar "
                            "el array mientras esa tarea seguia viva. No es "
                            "recuperable: borralo y relanza ese indice."
                            % (sc, dups))
        f = work_fraction(sc, rows)
        fracs.append(f)
        _, rep, cell = position(sc, rows)
        where = "terminado" if cell is None else "n=%-6d p=%-3d r%d" % (cell[0], cell[1], rep)
        left = ""
        if args.elapsed and f >= 0.01:
            left = "%.1f h" % (args.elapsed * (1 - f) / f)
        elif args.elapsed:
            # Below a percent of the work, dividing by the fraction done turns
            # any rounding into a wild number. Say nothing instead.
            left = "-"
        print("%-4d %-7d %-8.1f %-10.1f %-14s %s"
              % (sc, rows, 100.0 * rows / (N_SIMS * len(p_list(sc)) * len(N_LIST)),
                 100.0 * f, where, left))

    worst = min(fracs)
    print("\ntrabajo completado: %.1f%% de media, %.1f%% en la tarea mas lenta"
          % (100 * sum(fracs) / len(fracs), 100 * worst))
    if args.elapsed:
        print("con %.0f h transcurridas, la mas lenta necesita otras %.1f h (%.1f dias)"
              % (args.elapsed, args.elapsed * (1 - worst) / worst,
                 args.elapsed * (1 - worst) / worst / 24))
    for w in warnings:
        print("\n" + w)
    if bad:
        print("\nLas cifras de arriba no significan nada para los escenarios %s: "
              "con replicas duplicadas el numero de filas ya no corresponde a "
              "ninguna posicion de la rejilla."
              % ", ".join(str(x) for x in bad))
    return 0


if __name__ == "__main__":
    sys.exit(main())
