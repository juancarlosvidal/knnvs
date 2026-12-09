#!/usr/bin/env python3
"""
update_paper_tables.py
----------------------
Rewrite the MSE numbers of the simulation tables inside the paper's main.tex
from the current simulation CSVs, marking every value that changed.

The paper's sources are not part of this repository, so the path to main.tex
is given on the command line.

What it touches and what it does not
------------------------------------
Only the numeric cells of the data rows are rewritten. Captions, labels,
column specifications, indentation and the existing revision markup
(\\color{red} blocks from the previous round) are left byte for byte as they
are, so that a diff of main.tex shows the numbers and nothing else.

Each rewritten value is wrapped in \\nw{...}, defined in the preamble as
\\textcolor{blue}{...}. Values that did not change are wrapped too, because a
table where only some cells are marked reads as if the rest had been checked
against something; marking the whole table says "these numbers come from the
new run". Use --only-changed for the opposite convention.

Rows are matched by (N, p) read off the table itself, not by position, so a
table whose rows are in a different order is still filled correctly.

Usage
-----
    python update_paper_tables.py ../KNN_R2/main.tex --check
    python update_paper_tables.py ../KNN_R2/main.tex
"""

import argparse
import csv
import os
import re
import shutil
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DECIMALS = 4

# LaTeX label -> (csv stem, regime directory)
TABLES = {
    "tab:low1": ("sim1", "low"),
    "tab:low2": ("sim2", "low"),
    "tab:low3": ("sim3", "low"),
    "tab:mod1": ("med1", "moderate"),
    "tab:mod2": ("med2", "moderate"),
    "tab:mod3": ("med3", "moderate"),
    "tab:mod4": ("med4", "moderate"),
    "tab:lar1": ("lar1", "large"),
    "tab:lar2": ("lar2", "large"),
    "tab:lar3": ("lar3", "large"),
    "tab:lar4": ("lar4", "large"),
    # Pending: add  "tab:cond12": ("cond12", "cond")  once hpc/cond12_process.sh
    # has run and sim/cond/data/cond12{,_no}.csv exist. Adding it before the
    # table is in main.tex makes this script exit on the missing-label check.
}

NEWCOMMAND = r"\newcommand{\nw}[1]{\textcolor{blue}{#1}}"


def read_mse(path):
    """-> {(N, p): (mean MSEA, mean MSEV)}."""
    acc = defaultdict(lambda: ([], []))
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            a, v = acc[(int(row["N"]), int(row["P"]))]
            a.append(float(row["MSEA"])); v.append(float(row["MSEV"]))
    return {k: (sum(a) / len(a), sum(v) / len(v)) for k, (a, v) in acc.items()}


def is_commented(src, pos):
    """True if pos sits after an unescaped % on its own line, i.e. in a comment.

    This matters because main.tex keeps older versions of several tables
    commented out, label and all. Matching \\begin{table*} with a regex finds
    those too -- the match starts at the backslash, after the %, so the block
    does not look commented from the inside. Writing into one of them would
    silently leave the live table untouched.
    """
    line_start = src.rfind("\n", 0, pos) + 1
    i = line_start
    while i < pos:
        if src[i] == "\\":
            i += 2
            continue
        if src[i] == "%":
            return True
        i += 1
    return False


def table_blocks(src):
    """-> {label: (start, end)} character offsets of each live table* environment."""
    out = {}
    for m in re.finditer(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", src, re.S):
        if is_commented(src, m.start()):
            continue
        body = m.group(0)
        for lm in re.finditer(r"\\label\{([^}]+)\}", body):
            if is_commented(src, m.start() + lm.start()):
                continue
            lab = lm.group(1)
            if lab in out:
                raise SystemExit(
                    "La etiqueta %s aparece en dos tablas sin comentar; "
                    "no puedo decidir cual actualizar." % lab)
            out[lab] = (m.start(), m.end())
            break
    return out


def p_values(block):
    """The p values of the column headers, in order."""
    return [int(x) for x in re.findall(r"\\multicolumn\{2\}\{c\}\{\$p=(\d+)\$\}", block)]


def strip_markup(field):
    """The bare number inside a cell that may already be wrapped."""
    f = field.strip()
    m = re.match(r"^\\(?:nw|textcolor\{[^}]*\})\{(.*)\}$", f)
    return m.group(1).strip() if m else f


def rewrite_block(block, mse_by_variant, p_list, only_changed, log):
    """Rewrite the numeric cells of every data row in one table.

    Each table holds two blocks, FS and No FS, which come from two different
    runs and therefore two different files: <tag>.csv and <tag>_no.csv. The
    variant is read off the \rotatebox label that opens each block and selects
    the source accordingly. Taking both blocks from one file silently fills
    them with the same numbers, which is exactly the comparison the table is
    there to make.
    """
    npair = 2 * len(p_list)
    variant, out = None, []
    for line in block.split("\n"):
        if re.search(r"\{No FS\}", line):
            variant = "No FS"
        elif re.search(r"\{FS\}", line):
            variant = "FS"

        stripped = line.rstrip()
        if not stripped.endswith("\\\\"):
            out.append(line); continue
        head, sep, _ = stripped.rpartition("\\\\")
        fields = head.split("&")
        if len(fields) < npair + 1:
            out.append(line); continue
        tail = fields[-npair:]
        if not all(re.match(r"^-?\d+\.?\d*$", strip_markup(f)) for f in tail if strip_markup(f)):
            out.append(line); continue
        if not all(strip_markup(f) for f in tail):
            out.append(line); continue

        n_field = strip_markup(fields[-npair - 1]).replace(r"\,", "").replace(",", "")
        if not n_field.isdigit():
            out.append(line); continue
        N = int(n_field)

        new_tail = []
        for idx, old_field in enumerate(tail):
            p = p_list[idx // 2]
            mse = mse_by_variant.get(variant)
            if mse is None:
                log.append("  SIN variante FS/No FS en la fila N=%d" % N)
                new_tail.append(old_field); continue
            if (N, p) not in mse:
                log.append("  FALTA en los datos (%s): N=%d p=%d" % (variant, N, p))
                new_tail.append(old_field); continue
            value = mse[(N, p)][idx % 2]
            new = "%.*f" % (DECIMALS, value)
            old = strip_markup(old_field)
            changed = old != new
            if changed:
                log.append("  %-5s N=%-7d p=%-4d %-6s %10s -> %-10s" % (
                    variant, N, p, ("mean" if idx % 2 == 0 else "var"), old, new))
            lead = re.match(r"^(\s*)", old_field).group(1) or " "
            trail = " " if old_field.endswith(" ") else ""
            body = r"\nw{%s}" % new if (changed or not only_changed) else new
            new_tail.append("%s%s%s" % (lead, body, trail))
        out.append("&".join(fields[:-npair] + new_tail) + sep)
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main_tex")
    ap.add_argument("--root", default=REPO)
    ap.add_argument("--check", action="store_true", help="report, do not write")
    ap.add_argument("--only-changed", action="store_true",
                    help="wrap only the cells whose value actually changed")
    args = ap.parse_args()

    src = open(args.main_tex).read()
    blocks = table_blocks(src)
    missing = [lab for lab in TABLES if lab not in blocks]
    if missing:
        sys.exit("No encuentro estas tablas en %s: %s" % (args.main_tex, ", ".join(missing)))

    edits, total = [], 0
    for lab, (tag, regime) in TABLES.items():
        sources = {"FS": tag + ".csv", "No FS": tag + "_no.csv"}
        mse_by_variant = {}
        for variant, name in sources.items():
            path = os.path.join(args.root, "sim", regime, "data", name)
            if not os.path.exists(path):
                sys.exit("Falta %s" % path)
            mse_by_variant[variant] = read_mse(path)
        start, end = blocks[lab]
        block = src[start:end]
        p_list = p_values(block)
        if not p_list:
            sys.exit("%s: no consigo leer los valores de p de la cabecera" % lab)
        log = []
        new_block = rewrite_block(block, mse_by_variant, p_list, args.only_changed, log)
        print("%-10s %-6s p=%s  %d celdas cambiadas" % (lab, tag, p_list, len(log)))
        for line in log[:4]:
            print(line)
        if len(log) > 4:
            print("  ... y %d mas" % (len(log) - 4))
        total += len(log)
        if new_block != block:
            edits.append((start, end, new_block))

    print("\n%d celdas cambiadas en %d tablas" % (total, len(edits)))
    if args.check:
        print("--check: no se escribe nada")
        return

    for start, end, new_block in sorted(edits, reverse=True):
        src = src[:start] + new_block + src[end:]

    if NEWCOMMAND not in src:
        anchor = "\\usepackage{xcolor}%"
        if anchor not in src:
            sys.exit("No encuentro \\usepackage{xcolor} para anclar \\nw")
        src = src.replace(anchor, anchor + "\n% Marca de los valores actualizados en esta revision\n" + NEWCOMMAND, 1)
        print("Anadido \\nw al preambulo")

    backup = args.main_tex + ".bak"
    if not os.path.exists(backup):
        shutil.copy2(args.main_tex, backup)
        print("Backup en %s" % backup)
    open(args.main_tex, "w").write(src)
    print("Escrito %s" % args.main_tex)


if __name__ == "__main__":
    main()
