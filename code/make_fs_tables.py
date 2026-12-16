#!/usr/bin/env python3
"""
make_fs_tables.py
-----------------
Emit the LaTeX for the feature-selection validation tables of Appendix
"Feature Selection Validation" (tab:scenario<N>alpha001), from the LASSO
comparison CSVs.

Why these are regenerated rather than patched in place
-----------------------------------------------------
The nine tables in the revision cannot be fixed cell by cell. Compared with
the current CSVs their values differ by up to 0.96 on metrics bounded in
[0, 1], and for Scenarios 4 to 7 the paper's last column is p = 25 where the
DGP now uses p = 50, so five of twenty rows have no counterpart at all. They
are replaced whole, and Scenarios 10 to 12, which the revision does not have,
are added.

Each value is wrapped in \\nw{}, as update_paper_tables.py does for the MSE
tables, including values that did not change: a table where only some cells
are marked reads as if the rest had been checked against something.

Usage
-----
    python3 make_fs_tables.py                      # every scenario, to stdout
    python3 make_fs_tables.py --only 1,10,11,12
    python3 make_fs_tables.py --outdir sim/tables  # one .tex per scenario
    python3 make_fs_tables.py --no-mark            # without \\nw{}
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ALPHA = '0.01'
DECIMALS = 6
N_SIMS = 300

# CSV column -> table column, in the order the table prints them.
COLS = ['ACC_FA_KNN', 'FPR_FA_KNN', 'ACC_FA_LAS', 'FPR_FA_LAS',
        'ACC_FV_KNN', 'FPR_FV_KNN', 'ACC_FV_LAS', 'FPR_FV_LAS']

HEAD = (r'n & p & $\text{ACC}^{\mu}_{k\text{-NN}}$ & '
        r'$\text{FPR}^{\mu}_{k\text{-NN}}$ & $\text{ACC}^{\mu}_{\text{Lasso}}$ & '
        r'$\text{FPR}^{\mu}_{\text{Lasso}}$ & $\text{ACC}^{\sigma^2}_{k\text{-NN}}$ & '
        r'$\text{FPR}^{\sigma^2}_{k\text{-NN}}$ & '
        r'$\text{ACC}^{\sigma^2}_{\text{Lasso}}$ & '
        r'$\text{FPR}^{\sigma^2}_{\text{Lasso}}$ \\')

CAPTION = (r'Comparison of VS-$k$-NN and Lasso accuracy (ACC) and false '
           r'positive rate (FPR) for feature selection targeting the mean '
           r'and variance in Scenario~%d with $\alpha=%s$.')


def read_scenario(path):
    """-> {(N, p): [mean of each column]}, and the replicate count per cell."""
    acc = defaultdict(lambda: defaultdict(list))
    with open(path, newline='') as fh:
        for row in csv.DictReader(fh):
            k = (int(float(row['N'])), int(float(row['P'])))
            for c in COLS:
                acc[k][c].append(float(row[c]))
    medias = {k: [sum(v[c]) / len(v[c]) for c in COLS] for k, v in acc.items()}
    reps = {k: len(v[COLS[0]]) for k, v in acc.items()}
    return medias, reps


def table(scenario, medias, mark=True):
    val = (lambda x: r'\nw{%.*f}' % (DECIMALS, x)) if mark else (
        lambda x: '%.*f' % (DECIMALS, x))
    out = [r'\begin{table*}',
           r'\caption{' + CAPTION % (scenario, ALPHA) + '}',
           r'\label{tab:scenario%dalpha001}' % scenario,
           r'\centering',
           r'\footnotesize',
           r'\begin{tabular}{rrrrrrrrrr}',
           r'\toprule',
           HEAD,
           r'\midrule']
    for (n, p) in sorted(medias):
        out.append('%d & %d & %s \\\\'
                   % (n, p, ' & '.join(val(x) for x in medias[(n, p)])))
    out += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None, help='e.g. 1,10,11,12')
    ap.add_argument('--outdir', default=None)
    ap.add_argument('--no-mark', action='store_true')
    ap.add_argument('--root', default=REPO)
    args = ap.parse_args()

    quiere = ([int(x) for x in args.only.split(',')] if args.only
              else list(range(1, 13)))
    problemas = 0
    for s in quiere:
        path = os.path.join(args.root, 'sim', 'lasso', 'data',
                            'lasso_scenario_%d_%s.csv' % (s, ALPHA))
        if not os.path.exists(path):
            print('escenario %d: no existe %s' % (s, path), file=sys.stderr)
            problemas += 1
            continue
        medias, reps = read_scenario(path)
        # An incomplete cell would silently produce a mean over fewer
        # replicates than the caption claims, so say so loudly.
        flojas = {k: r for k, r in reps.items() if r != N_SIMS}
        if flojas:
            print('escenario %d: celdas con != %d replicas: %s'
                  % (s, N_SIMS, sorted(flojas.items())), file=sys.stderr)
            problemas += 1
        tex = table(s, medias, mark=not args.no_mark)
        if args.outdir:
            d = os.path.join(args.root, args.outdir) if not os.path.isabs(
                args.outdir) else args.outdir
            os.makedirs(d, exist_ok=True)
            fn = os.path.join(d, 'fs_scenario_%d.tex' % s)
            with open(fn, 'w') as fh:
                fh.write(tex + '\n')
            print('escenario %2d: %2d celdas, %d replicas -> %s'
                  % (s, len(medias), N_SIMS, os.path.relpath(fn, args.root)))
        else:
            print(tex)
            print()
    return 1 if problemas else 0


if __name__ == '__main__':
    sys.exit(main())
