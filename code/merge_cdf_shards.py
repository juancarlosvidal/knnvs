#!/usr/bin/env python3
"""
merge_cdf_shards.py
-------------------
Join the per-shard Table 5 CSVs back into one file per (n, p) cell.

A cell of Table 5 is split over several SLURM tasks so it can use several
machines at once (see hpc/cdf_process.sh). Each task writes
cdf_scenario_<s>_<alpha>_n<N>_p<P>_r<lo>-<hi>.csv; this joins the shards of a
cell into cdf_scenario_<s>_<alpha>_n<N>_p<P>.csv, in replicate order.

Because every replicate is seeded from (scenario, n, p, i), the merged file is
exactly what one serial run would have written, and that is checked here rather
than assumed: the SIM column must cover 0..B-1 once each, with no gap and no
repeat. A gap means a task is still running or died; a repeat means two shards
were given overlapping ranges.

Usage
-----
    python3 merge_cdf_shards.py sim/cdf/data
    python3 merge_cdf_shards.py --expect 50 sim/cdf/data
"""

import argparse
import csv
import glob
import io
import os
import re
import sys
from collections import defaultdict

SHARD_RE = re.compile(
    r'^(?P<stem>cdf_scenario_.+?_n\d+_p\d+)_r(?P<lo>\d+)-(?P<hi>\d+)\.csv$')


def read_rows(path):
    with open(path, newline='') as fh:
        raw = fh.read()
    rows = list(csv.reader(io.StringIO(raw)))
    if not rows:
        return None, []
    header, body = rows[0], rows[1:]
    # A task killed mid-write leaves a last line with no terminator.
    if raw and not raw.endswith(('\n', '\r')) and body:
        body = body[:-1]
    return header, [r for r in body if len(r) == len(header)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('directory')
    ap.add_argument('--expect', type=int, default=None,
                    help='Replicates per cell; default: the max hi of its shards')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    shards = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(args.directory, '*.csv'))):
        m = SHARD_RE.match(os.path.basename(path))
        if m:
            shards[m.group('stem')].append(
                (int(m.group('lo')), int(m.group('hi')), path))
    if not shards:
        sys.exit('no hay ficheros de shard (…_r<lo>-<hi>.csv) en %s'
                 % args.directory)

    print('%-34s %7s %7s %s' % ('celda', 'shards', 'filas', 'estado'))
    print('-' * 72)
    incompletas = 0
    for stem in sorted(shards):
        parts = sorted(shards[stem])
        header = None
        por_sim = {}
        repes = []
        for lo, hi, path in parts:
            h, body = read_rows(path)
            if h is None:
                continue
            if header is None:
                header = h
            elif h != header:
                sys.exit('%s tiene otra cabecera que el resto de su celda' % path)
            i_sim = header.index('SIM')
            for r in body:
                sim = int(float(r[i_sim]))
                if sim in por_sim and por_sim[sim] != r:
                    repes.append(sim)
                por_sim[sim] = r

        esperado = args.expect if args.expect else max(hi for _, hi, _ in parts)
        faltan = [i for i in range(esperado) if i not in por_sim]
        estado = 'completa'
        if repes:
            estado = 'REPETIDAS: %s' % sorted(set(repes))[:5]
        elif faltan:
            estado = 'faltan %d de %d (p.ej. %s)' % (
                len(faltan), esperado, faltan[:5])
            incompletas += 1
        print('%-34s %7d %7d %s'
              % (stem, len(parts), len(por_sim), estado))

        if repes:
            sys.exit('aborto: dos shards de %s cubren la misma replica' % stem)
        if args.dry_run or faltan:
            continue
        out = os.path.join(args.directory, stem + '.csv')
        if os.path.exists(out):
            print('   ya existe %s, no lo sobreescribo' % os.path.basename(out))
            continue
        with open(out, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(header)
            for i in range(esperado):
                w.writerow(por_sim[i])
        print('   -> %s' % os.path.basename(out))

    print()
    print('celdas: %d   incompletas: %d' % (len(shards), incompletas))
    if args.dry_run:
        print('(dry-run: no se escribio nada)')


if __name__ == '__main__':
    main()
