#!/usr/bin/env python3
"""
make_cond_table.py
------------------
Emit the LaTeX for a mean/variance estimation table (the tab:low*, tab:mod*,
tab:lar* family), from the MSE CSVs of a scenario with and without feature
selection.

update_paper_tables.py rewrites the numbers of a table that is already in
main.tex; it cannot add one, and it exits on a label it cannot find. This
writes the whole environment, which is what Scenario 12 needs: its runs exist
(sim/cond/data/cond12{,_no}.csv) but the paper has no table to put them in.

The format follows the existing tables exactly, including the rotated FS and
No FS row labels, so a generated table sits beside them without standing out.
Values are wrapped in \\nw{}; for a table that is wholly new the \\color{red}
of the previous revision round is not carried over.

Usage
-----
    python3 make_cond_table.py cond12 cond 12 --caption-regime "large-$p$"
    python3 make_cond_table.py lar3 large 10        # para validar contra el paper
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DECIMALS = 4
N_SIMS = 300

CAPTION = (r'Performance evaluations in Scenario~%d (%s regime) of the '
           r'estimators $\overline{x}$ and $\hat{v}$ for the different '
           r'VS-$k$-NN settings described in the text, with and without '
           r'feature selection. We report the mean squared error, averaging '
           r'over %d Monte Carlo simulations.')


def read_mse(path):
    """-> {(N, p): (mean MSEA, mean MSEV)}, plus replicates per cell."""
    acc = defaultdict(lambda: ([], []))
    with open(path, newline='') as fh:
        for row in csv.DictReader(fh):
            a, v = acc[(int(float(row['N'])), int(float(row['P'])))]
            a.append(float(row['MSEA']))
            v.append(float(row['MSEV']))
    medias = {k: (sum(a) / len(a), sum(v) / len(v)) for k, (a, v) in acc.items()}
    reps = {k: len(a) for k, (a, _) in acc.items()}
    return medias, reps


def miles(n):
    """5000 -> 5\\,000, as the existing tables write it."""
    return '{}\\,{:03d}'.format(n // 1000, n % 1000) if n >= 1000 else str(n)


def bloque(etiqueta, medias, ns, ps, mark):
    val = (lambda x: r'\nw{%.*f}' % (DECIMALS, x)) if mark else (
        lambda x: '%.*f' % (DECIMALS, x))
    out = []
    for i, n in enumerate(ns):
        celdas = []
        for p in ps:
            a, v = medias[(n, p)]
            celdas += [val(a), val(v)]
        if i == 0:
            cabeza = (r'                \parbox[t]{2mm}{\multirow{%d}{*}'
                      r'{\rotatebox[origin=c]{90}{%s}}} & %s'
                      % (len(ns), etiqueta, miles(n)))
        else:
            cabeza = '        & %s' % miles(n)
        out.append('%s & %s \\\\' % (cabeza, ' & '.join(celdas)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stem', help='e.g. cond12, lar3')
    ap.add_argument('regime', help='subdirectory of sim/, e.g. cond, large')
    ap.add_argument('scenario', type=int)
    ap.add_argument('--label', default=None, help='default: tab:<stem>')
    ap.add_argument('--caption-regime', default=r'large-$p$')
    ap.add_argument('--no-mark', action='store_true')
    ap.add_argument('--root', default=REPO)
    args = ap.parse_args()

    base = os.path.join(args.root, 'sim', args.regime, 'data')
    fs, reps_fs = read_mse(os.path.join(base, args.stem + '.csv'))
    no, reps_no = read_mse(os.path.join(base, args.stem + '_no.csv'))

    if set(fs) != set(no):
        sys.exit('las celdas con y sin seleccion no coinciden')
    flojas = {k: r for k, r in list(reps_fs.items()) + list(reps_no.items())
              if r != N_SIMS}
    if flojas:
        sys.exit('celdas con != %d replicas: %s' % (N_SIMS, sorted(flojas.items())))

    ns = sorted({k[0] for k in fs})
    ps = sorted({k[1] for k in fs})
    mark = not args.no_mark
    label = args.label or ('tab:' + args.stem)

    cab_p = ' & '.join(r'\multicolumn{2}{c}{$p=%d$}' % p for p in ps)
    cab_e = ' & '.join(r'$\overline{x}$ & $\hat{v}$' for _ in ps)

    out = [r'\begin{table*}[!t]',
           '\t' + r'\caption{' + CAPTION % (args.scenario, args.caption_regime,
                                            N_SIMS) + '}',
           '    ' + r'\label{%s}' % label,
           '    ' + r'\centering',
           '    ' + r'\footnotesize',
           '        ' + r'\begin{tabular}{c|c|%s}' % ('|'.join('cc' for _ in ps)),
           '                ' + r'\multicolumn{2}{c}{$\;$} & %s  \\' % cab_p,
           '                ' + r'& $N$ & %s \\' % cab_e,
           '                ' + r'\hline']
    out += bloque('FS', fs, ns, ps, mark)
    out.append('                ' + r'\hline')
    out += bloque('No FS', no, ns, ps, mark)
    out += ['                ' + r'\hline',
            '        ' + r'\end{tabular}',
            r'\end{table*}']
    print('\n'.join(out))


if __name__ == '__main__':
    main()
