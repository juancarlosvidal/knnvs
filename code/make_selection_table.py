#!/usr/bin/env python3
"""
make_selection_table.py
-----------------------
Variable-selection metrics for every scenario, recomputed from the p-values
stored in the simulation CSVs.

Why not use the ACC_FS_A / ACC_FS_V columns
-------------------------------------------
Two reasons.

1. Until this was fixed, the `fa_gt` / `fv_gt` arrays in the simulation
   scripts disagreed with the `f0` / `g0` that generate the data, because
   `z[0:7]` is indices 0..6 while the ground truth was written as
   `[0,...,7]`. Seven of the eleven scripts were affected, so the stored ACC
   columns are wrong for every replicate written before the fix. The
   p-values are not: they come straight from the t-tests.

2. Even when correct, that accuracy is
       |selected & truth| / max(|selected|, |truth|),
   which folds false positives and false negatives into one number and is
   identically 0 whenever the true support is empty, since `select_features`
   never returns an empty set. It is what makes the accuracy of the variance
   selection appear to *fall* as n grows. TPR and FPR reported separately
   say what actually happens.

Selection rule, reproduced exactly from select_features():
    select j  iff  p_j < alpha / p_total ;  if none pass, select all.

Usage
-----
    python make_selection_table.py                     # all scenarios
    python make_selection_table.py --only lar3,med2
    python make_selection_table.py --latex             # LaTeX bodies
    python make_selection_table.py --baseline sim/resultados_v1
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ALPHA = 0.01

# scenario -> (regime, true mean support, true variance support)
#
# Read off f0 / g0, not off fa_gt / fv_gt:
#   sim1  f0 = 5 z1 + 5 z2            g0 = 1
#   sim2  f0 = 0                      g0 = 5 z0
#   sim3  f0 = 5 z1 + 5 z2            g0 = 5 z0
#   med1  f0 = 5 sum z[0:3]           g0 = 1
#   med2  f0 = 0                      g0 = 5 sum z[0:3]
#   med3  f0 = 5 sum z[0:2]           g0 = 5 z3 + 5 z4
#   med4  f0 = 5 sum z[0:3]           g0 = 5 sum z[1:4]
#   lar1  f0 = 5 sum z[0:7]           g0 = 1
#   lar2  f0 = 0                      g0 = 5 sum z[0:7]
#   lar3  f0 = 5 sum z[0:5]           g0 = 5 sum z[7:9]
#   lar4  f0 = 5 sum z[0:3]           g0 = 5 sum z[5:9]
SCENARIOS = {
    "sim1": ("low",      {1, 2},            set()),
    "sim2": ("low",      set(),             {0}),
    "sim3": ("low",      {1, 2},            {0}),
    "med1": ("moderate", {0, 1, 2},         set()),
    "med2": ("moderate", set(),             {0, 1, 2}),
    "med3": ("moderate", {0, 1},            {3, 4}),
    "med4": ("moderate", {0, 1, 2},         {1, 2, 3}),
    "lar1": ("large",    set(range(7)),     set()),
    "lar2": ("large",    set(),             set(range(7))),
    "lar3": ("large",    set(range(5)),     {7, 8}),
    "lar4": ("large",    {0, 1, 2},         {5, 6, 7, 8}),
}
ORDER = ["sim1", "sim2", "sim3", "med1", "med2", "med3", "med4",
         "lar1", "lar2", "lar3", "lar4"]


def parse_pvalues(field):
    """Parse a numpy array repr as written by csv.writer (may span lines)."""
    out = []
    for tok in field.strip().strip("[]").split():
        try:
            out.append(float(tok.strip("[],")))
        except ValueError:
            pass
    return np.asarray(out, dtype=float)


def selected(pvalues, p_total):
    """The set select_features would return, fallback included."""
    idx = np.flatnonzero(pvalues < ALPHA / p_total)
    if idx.size == 0:
        return set(range(pvalues.size)), True      # degenerate fallback
    return set(idx.tolist()), False


def metrics(path, truth):
    """-> {(N, p): {metric: value}} for one CSV and one true support."""
    acc = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            N, p = int(row["N"]), int(row["P"])
            for col, S in (("PVA", truth[0]), ("PVV", truth[1])):
                pv = parse_pvalues(row[col])
                if pv.size != p:
                    acc[(N, p)]["malformed"].append(1.0)
                    continue
                sel, degenerate = selected(pv, p)
                neg = set(range(p)) - S
                tag = "a" if col == "PVA" else "v"
                d = acc[(N, p)]
                d["exact_" + tag].append(float(sel == S))
                d["fpr_" + tag].append(len(sel & neg) / len(neg) if neg else np.nan)
                d["nsel_" + tag].append(float(len(sel)))
                # a null support cannot be "recovered": the fallback forbids
                # the empty set. What matters there is whether the test
                # rejected nothing, i.e. correctly found no dependence.
                if S:
                    d["tpr_" + tag].append(len(sel & S) / len(S))
                    d["null_" + tag].append(np.nan)
                else:
                    d["tpr_" + tag].append(np.nan)
                    d["null_" + tag].append(float(degenerate))
    return acc


def mean(values):
    v = [x for x in values if not np.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


def fmt(x):
    return "  n/a" if np.isnan(x) else "%.3f" % x


def report(tag, root, baseline=None):
    regime, S_a, S_v = SCENARIOS[tag]
    path = os.path.join(root, "sim", regime, "data", tag + ".csv")
    if not os.path.exists(path):
        print("%s: no existe %s" % (tag, path), file=sys.stderr)
        return
    cur = metrics(path, (S_a, S_v))
    base = None
    if baseline:
        bp = os.path.join(baseline, tag + ".csv")
        if os.path.exists(bp):
            base = metrics(bp, (S_a, S_v))

    print("=" * 78)
    print("%s   soporte media = %s   soporte varianza = %s"
          % (tag, sorted(S_a) or "vacio", sorted(S_v) or "vacio"))
    print("=" * 78)
    cols = ["exact_a", "tpr_a", "fpr_a", "exact_v", "tpr_v", "fpr_v", "null_v"]
    print("%-8s %-5s %-5s | %s" % ("N", "p", "reps",
                                   " ".join("%-7s" % c for c in cols)))
    for (N, p) in sorted(cur):
        d = cur[(N, p)]
        reps = len(d["exact_a"])
        if d.get("malformed"):
            print("  %d filas con PVA/PVV de longitud != p" % len(d["malformed"]),
                  file=sys.stderr)
        line = "%-8d %-5d %-5d | %s" % (
            N, p, reps, " ".join("%-7s" % fmt(mean(d[c])) for c in cols))
        if base and (N, p) in base:
            b = base[(N, p)]
            line += "\n%-8s %-5s %-5s | %s   <- base" % (
                "", "", len(b["exact_a"]),
                " ".join("%-7s" % fmt(mean(b[c])) for c in cols))
        print(line)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=REPO)
    ap.add_argument("--baseline", default=None,
                    help="directory of old CSVs to compare against")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None

    print("Regla de seleccion: p_j < %.3g / p   (si ninguna pasa, se usan todas)" % ALPHA)
    print("exact = recuperacion exacta del soporte; null_v = fraccion de replicas")
    print("en que el test no rechazo nada (lo correcto cuando la varianza es constante)")
    print()
    for tag in ORDER:
        if only and tag not in only:
            continue
        base = args.baseline
        if base and not os.path.isabs(base):
            base = os.path.join(REPO, base)
        report(tag, args.root, base)


if __name__ == "__main__":
    main()
