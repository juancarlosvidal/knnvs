#!/usr/bin/env python3
"""
split_cdf_cells.py
------------------
Split the single Table 5 CSV into one file per (n, p) cell, which is the
layout sim_cdf.py expects once it is given -N/-P.

Why this exists
---------------
Table 5 was launched as one serial process over the whole 20-cell grid. That
cannot finish: fitting a gamlss with pb() smoothers costs ~n^1.71 per replicate
(measured: 36.4 s of a 59.0 s replicate at n=8000 is the pb() fit alone), so a
single n=100000 cell is ~856 cluster hours against a 196 h wall. Splitting the
grid into one array task per cell is what makes the remaining cells run in
parallel, and each task needs its own resumable CSV: two cells appending to one
file would interleave their rows, and resume_csv maps a row count to a position
in the grid, so it would resume the wrong cell.

The rows already computed are the only record of ~160 hours of cluster time, so
this script never deletes anything: the input is kept and the per-cell files are
written beside it.

Usage
-----
    python3 split_cdf_cells.py sim/cdf/data/cdf_scenario_12_0.01.csv
    python3 split_cdf_cells.py --dry-run sim/cdf/data/cdf_scenario_12_0.01.csv
"""

import argparse
import csv
import io
import os
import sys
from collections import OrderedDict

# Replicates per n, as in hpc/cdf_process.sh. B varies by row because a
# replicate costs ~0.9 h at n=50000 and ~2.9 h at n=100000 of cluster time.
B_BY_N = {5000: 300, 10000: 300, 20000: 300, 50000: 200, 100000: 60}
B_DEFAULT = 300


def read_rows(path):
    """Rows of the CSV, with the truncated tail dropped as resume_csv does."""
    with open(path, newline='') as fh:
        raw = fh.read()
    rows = list(csv.reader(io.StringIO(raw)))
    if not rows:
        sys.exit('%s esta vacio' % path)
    header, body = rows[0], rows[1:]
    # A run killed mid-write leaves a last line with no terminator. resume_csv
    # drops it; so must this, or the cell inherits a half-written row.
    if raw and not raw.endswith(('\n', '\r')) and body:
        body = body[:-1]
    body = [r for r in body if len(r) == len(header)]
    return header, body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv_path')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    header, body = read_rows(args.csv_path)
    for col in ('N', 'P'):
        if col not in header:
            sys.exit('la cabecera no tiene columna %s: %s' % (col, header))
    i_n, i_p = header.index('N'), header.index('P')

    # Order preserved: within a cell the row order is the replicate order, and
    # resume_csv continues from the count.
    cells = OrderedDict()
    for r in body:
        cells.setdefault((int(float(r[i_n])), int(float(r[i_p]))), []).append(r)

    stem, ext = os.path.splitext(args.csv_path)
    total = 0
    print('%-10s %-7s %7s  %s' % ('n', 'p', 'filas', 'fichero'))
    print('-' * 70)
    for (n, p), rows in cells.items():
        out = '%s_n%d_p%d%s' % (stem, n, p, ext)
        b = B_BY_N.get(n, B_DEFAULT)
        estado = 'completa' if len(rows) == b else 'parcial (de %d)' % b
        if len(rows) > b:
            sys.exit('celda n=%d p=%d tiene %d filas, mas de las %d que le '
                     'tocan: aborto' % (n, p, len(rows), b))
        print('%-10d %-7d %7d  %s  (%s)'
              % (n, p, len(rows), os.path.basename(out), estado))
        total += len(rows)
        if args.dry_run:
            continue
        if os.path.exists(out):
            sys.exit('ya existe %s: no lo sobreescribo' % out)
        with open(out, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)

    print()
    print('celdas: %d   filas repartidas: %d   filas leidas: %d'
          % (len(cells), total, len(body)))
    if total != len(body):
        sys.exit('ERROR: se perdieron filas en el reparto')
    print('el fichero original se conserva intacto:', args.csv_path)
    if args.dry_run:
        print('(dry-run: no se escribio nada)')


if __name__ == '__main__':
    main()
