#!/usr/bin/env python3
"""
rerun_block.py
--------------
Re-run one sample-size block of the simulation scripts without repeating the
whole campaign, then splice the new rows back into the existing CSVs.

Why this is exact
-----------------
Every simulation script seeds the global RNG once (`random.seed(1)`,
`np.random.seed(1)`) and then draws sequentially inside the loop
`for n in n_list: for p in p_list: for i in range(n_sims)`. `initialize_knn`
and `select_features` use their own RandomState objects, so `simulate()` is
the only consumer of the global stream. Truncating `n_list` to a prefix
therefore reproduces the simulated data of those combinations bit for bit,
and the rows are directly comparable to the ones they replace.

Because the CSV rows are written combo-major / replicate-minor, the block for
the first `len(prefix)` sample sizes is exactly the first
`len(prefix) * len(p_list) * n_sims` data rows of the file.

Usage
-----
    python rerun_block.py generate            # write patched copies to ./_rerun
    python rerun_block.py run                 # execute them (prints timings)
    python rerun_block.py splice              # merge results into sim/*/data
    python rerun_block.py check               # verify row counts, no writes

Options:
    --n 5000            sample sizes to re-run (repeatable, default 5000)
    --only sim1,lar3    restrict to these scenarios
    --dir _rerun        working directory for the patched copies
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# scenario -> (script stem, output csv stem, regime directory)
SCENARIOS = [
    ("sim1", "low_1", "low"),
    ("sim2", "low_2", "low"),
    ("sim3", "low_3", "low"),
    ("med1", "med_1", "moderate"),
    ("med2", "med_2", "moderate"),
    ("med3", "med_3", "moderate"),
    ("med4", "med_4", "moderate"),
    ("lar1", "lar_1", "large"),
    ("lar2", "lar_2", "large"),
    ("lar3", "lar_3", "large"),
    ("lar4", "lar_4", "large"),
]

N_SIMS = 300
HEADER = ['DESC', 'N_SIMS', 'ACC_FS_A', 'PVA', 'ACC_FS_V', 'PVV',
          'N', 'P', 'KA', 'KV', 'MSEA', 'MSEV']


def variants(only):
    """Yield (tag, script_file, out_csv, regime) for every file to re-run.

    An --only entry may name either a scenario ("lar2", both variants) or a
    single variant ("lar2_no"), so that one variant can be treated apart from
    the other when only one of them has been re-run.
    """
    for tag, stem, regime in SCENARIOS:
        for vtag, script, out_csv in ((tag, stem + ".py", tag + ".csv"),
                                      (tag + "_no", stem + "_no.py", tag + "_no.csv")):
            if only and vtag not in only and tag not in only:
                continue
            yield vtag, script, out_csv, regime


def read_list(src, name):
    m = re.search(r"^ *%s = (\[[^\]]*\])" % name, src, re.M)
    if m is None:
        raise SystemExit("cannot find %s in script" % name)
    return m.group(0), eval(m.group(1))


def cmd_generate(args):
    work = os.path.join(HERE, args.dir)
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    for fn in ("knnvs.py", "sim_utils.py"):
        shutil.copy2(os.path.join(HERE, fn), work)

    for tag, script, out_csv, _ in variants(args.only):
        src = open(os.path.join(HERE, script)).read()
        n_line, n_list = read_list(src, "n_list")
        _, p_list = read_list(src, "p_list")

        keep = [t for t in n_list if t[0] in args.n]
        if len(keep) != len(args.n):
            raise SystemExit(
                "%s: n_list %s does not contain all of %s" % (script, n_list, args.n))
        if keep != n_list[:len(keep)]:
            raise SystemExit(
                "%s: %s is not a PREFIX of n_list %s. The seed stream would not "
                "match, so the re-run would not be comparable." % (script, keep, n_list))

        src = src.replace(n_line, "    n_list = %r" % (keep,))
        out_m = re.search(r"""^ *OUTFILE = ['"]([^'"]+)['"]""", src, re.M)
        src = src.replace(out_m.group(0), '    OUTFILE = "%s"' % out_csv)
        open(os.path.join(work, script), "w").write(src)
        print("%-10s %-14s rows esperadas = %d combos x %d = %d"
              % (tag, script, len(keep) * len(p_list), N_SIMS,
                 len(keep) * len(p_list) * N_SIMS))
    print("\nCopias en %s" % work)


def cmd_run(args):
    work = os.path.join(HERE, args.dir)
    env = dict(os.environ, PYTHONPATH=work)
    total = time.time()
    for tag, script, out_csv, _ in variants(args.only):
        path = os.path.join(work, script)
        if not os.path.exists(path):
            raise SystemExit("falta %s: ejecuta 'generate' primero" % path)
        if os.path.exists(os.path.join(work, out_csv)):
            print("%-10s ya existe %s, lo salto" % (tag, out_csv))
            continue
        t = time.time()
        r = subprocess.run([sys.executable, script], cwd=work, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if r.returncode != 0:
            sys.stderr.write(r.stderr.decode()[-2000:])
            raise SystemExit("%s fallo con codigo %d" % (script, r.returncode))
        print("%-10s %6.1f min -> %s" % (tag, (time.time() - t) / 60, out_csv))
    print("\nTotal %.1f min" % ((time.time() - total) / 60))


def load_rows(path):
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows or rows[0] != HEADER:
        raise SystemExit("%s: cabecera inesperada" % path)
    return rows[1:]


def cmd_splice(args, dry=False):
    work = os.path.join(HERE, args.dir)
    for tag, script, out_csv, regime in variants(args.only):
        new_path = os.path.join(work, out_csv)
        old_path = os.path.join(REPO, "sim", regime, "data", out_csv)
        if not os.path.exists(new_path):
            print("%-10s SIN RESULTADO NUEVO (%s)" % (tag, out_csv))
            continue
        if not os.path.exists(old_path):
            print("%-10s no existe el original %s" % (tag, old_path))
            continue

        new_rows = load_rows(new_path)
        old_rows = load_rows(old_path)

        # the block being replaced is the prefix of rows whose N is in args.n
        block = [r for r in old_rows if int(r[6]) in args.n]
        if old_rows[:len(block)] != block:
            raise SystemExit("%s: el bloque N=%s no es un prefijo del fichero"
                             % (out_csv, args.n))
        if len(new_rows) != len(block):
            raise SystemExit("%s: filas nuevas %d != bloque antiguo %d"
                             % (out_csv, len(new_rows), len(block)))

        status = "%-10s sustituye %d filas, conserva %d" % (
            tag, len(new_rows), len(old_rows) - len(block))
        if dry:
            print(status + "   (check, no escribe)")
            continue

        backup = old_path + ".pre_fold_floor"
        if not os.path.exists(backup):
            shutil.copy2(old_path, backup)
        tmp = old_path + ".tmp"
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(HEADER)
            w.writerows(new_rows)
            w.writerows(old_rows[len(block):])
        os.replace(tmp, old_path)
        print(status + "   (backup en %s)" % os.path.basename(backup))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["generate", "run", "splice", "check"])
    ap.add_argument("--n", type=int, action="append", default=None,
                    help="sample sizes to re-run (default: 5000)")
    ap.add_argument("--only", default=None, help="comma-separated scenarios")
    ap.add_argument("--dir", default="_rerun")
    args = ap.parse_args()
    args.n = args.n or [5000]
    args.only = set(args.only.split(",")) if args.only else None

    if args.action == "generate":
        cmd_generate(args)
    elif args.action == "run":
        cmd_run(args)
    elif args.action == "splice":
        cmd_splice(args)
    else:
        cmd_splice(args, dry=True)


if __name__ == "__main__":
    main()
