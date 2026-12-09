"""
make_table.py
-------------
Reads lar1.csv (with feature selection) and lar1_no.csv (without feature
selection), computes the mean MSE over the 300 Monte Carlo simulations for
every (N, p) combination, and prints the LaTeX table that matches tab:lar1.

Usage:
    python make_table.py [--fs lar1.csv] [--nofs lar1_no.csv]

Column names expected in each CSV:
    DESC, N_SIMS, ACC_FS_A, PVA, ACC_FS_V, PVV, N, P, KA, KV, MSEA, MSEV
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

# ── configuration ─────────────────────────────────────────────────────────────
DECIMALS = 4          # digits after the decimal point in the table

# The (N, p) grid is read off the data rather than hardcoded: the three
# regimes use different p grids (low 3/10/20/25, moderate 5/10/20/50, large
# 10/25/50/100), so a fixed grid only ever produced the right table for one
# of them and filled the rest with nan.

# scenario tag -> (regime directory, number in the paper's numbering)
# The regimes are numbered consecutively: low 1-3, moderate 4-7, large 8-11,
# which is what makes lar1 "Scenario 8" in the caption this script shipped with.
SCENARIOS = {
    "sim1": ("low", 1), "sim2": ("low", 2), "sim3": ("low", 3),
    "med1": ("moderate", 4), "med2": ("moderate", 5),
    "med3": ("moderate", 6), "med4": ("moderate", 7),
    "lar1": ("large", 8), "lar2": ("large", 9),
    "lar3": ("large", 10), "lar4": ("large", 11),
}
REGIME_NAME = {"low": "low", "moderate": "moderate", "large": "large"}

DEFAULT_CAPTION = (
    r"Performance evaluations in Scenario~%d (%s regime) of the estimators "
    r"$\overline{x}$ and $\hat{v}$ for the different VS-$k$-NN settings described "
    r"in the text, with and without feature selection. We report the mean squared "
    r"error, averaging over 300 Monte Carlo simulations.")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


# ── helpers ───────────────────────────────────────────────────────────────────
def read_csv(path: str) -> dict:
    """Return {(N, P): {'msea': [floats], 'msev': [floats]}}."""
    data: dict = defaultdict(lambda: {"msea": [], "msev": []})
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            key = (int(row["N"]), int(row["P"]))
            data[key]["msea"].append(float(row["MSEA"]))
            data[key]["msev"].append(float(row["MSEV"]))
    return data


def mean(values: list) -> float:
    return sum(values) / len(values) if values else float("nan")


def fmt(value: float) -> str:
    return f"{value:.{DECIMALS}f}"


# ── LaTeX generation ──────────────────────────────────────────────────────────
def build_table(fs_data: dict, nofs_data: dict, n_list: list, p_list: list,
                label: str, caption: str) -> str:
    lines = []

    colspec = "c|c|" + "|".join(["cc"] * len(p_list))
    pcols = " & ".join(r"\multicolumn{2}{c}{$p=%d$}" % p for p in p_list)
    estcols = " & ".join([r"$\overline{x}$ & $\hat{v}$"] * len(p_list))
    header = "\n".join([
        r"\begin{table*}[!t]",
        "\t\\caption{%s}" % caption,
        "\t\\label{%s}" % label,
        "\t\\centering",
        "\t\\begin{tabular}{%s}" % colspec,
        "\t\t\\multicolumn{2}{c}{$\\;$} & %s  \\\\" % pcols,
        "\t\t& $N$ & %s \\\\" % estcols,
        "\t\t\\hline",
    ])
    lines.append(header)

    def data_rows(data: dict, label: str) -> list:
        rows = []
        n_rows = len(n_list)
        for idx, n in enumerate(n_list):
            cells = []
            for p in p_list:
                key = (n, p)
                msea = mean(data[key]["msea"]) if key in data else float("nan")
                msev = mean(data[key]["msev"]) if key in data else float("nan")
                cells.append(f"{fmt(msea)} & {fmt(msev)}")
            row_data = " & ".join(cells)
            n_fmt = f"{n:,}".replace(",", r"\,")   # thin space thousands sep
            if idx == 0:
                prefix = (
                    rf"		\parbox[t]{{2mm}}{{\multirow{{{n_rows}}}{{*}}"
                    rf"{{\rotatebox[origin=c]{{90}}{{{label}}}}}}} & "
                )
            else:
                prefix = "        & "
            rows.append(f"{prefix}{n_fmt} & {row_data} \\\\")
        return rows

    # FS block
    for row in data_rows(fs_data, "FS"):
        lines.append(row)
    lines.append(r"		\hline")

    # No FS block
    for row in data_rows(nofs_data, "No FS"):
        lines.append(row)
    lines.append(r"		\hline")

    footer = r"""	\end{tabular}
\end{table*}"""
    lines.append(footer)

    return "\n".join(lines)


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Generate LaTeX table from simulation CSVs.")
    parser.add_argument("--scenario", default=None,
                        help="scenario tag (sim1..lar4); resolves paths, label and caption")
    parser.add_argument("--fs",   default=None, help="CSV with feature selection")
    parser.add_argument("--nofs", default=None, help="CSV without feature selection")
    parser.add_argument("--root", default=REPO, help="repository root for --scenario")
    parser.add_argument("--label",   default=None, help="LaTeX label (default: tab:<scenario>)")
    parser.add_argument("--caption", default=None, help="LaTeX caption")
    parser.add_argument("--out",  default=None, help="Output .tex file (default: stdout)")
    args = parser.parse_args()

    if args.scenario:
        if args.scenario not in SCENARIOS:
            sys.exit("Error: unknown scenario %r; expected one of %s"
                     % (args.scenario, ", ".join(SCENARIOS)))
        regime, number = SCENARIOS[args.scenario]
        data_dir = os.path.join(args.root, "sim", regime, "data")
        args.fs = args.fs or os.path.join(data_dir, args.scenario + ".csv")
        args.nofs = args.nofs or os.path.join(data_dir, args.scenario + "_no.csv")
        args.label = args.label or "tab:" + args.scenario
        args.caption = args.caption or DEFAULT_CAPTION % (number, REGIME_NAME[regime])
    if not args.fs or not args.nofs:
        sys.exit("Error: give --scenario, or both --fs and --nofs")
    if not args.label:
        sys.exit("Error: --label is required when --scenario is not given")
    if not args.caption:
        sys.exit("Error: --caption is required when --scenario is not given")

    data = {}
    for key, path in (("FS", args.fs), ("No FS", args.nofs)):
        try:
            data[key] = read_csv(path)
        except FileNotFoundError:
            sys.exit("Error: file not found: %s" % path)

    # The grid comes from the data. Both files must span the same one, or the
    # two halves of the table would not line up.
    grids = {k: (sorted({n for n, _ in d}), sorted({p for _, p in d}))
             for k, d in data.items()}
    if grids["FS"] != grids["No FS"]:
        sys.exit("Error: the two files span different grids:\n  FS    N=%s p=%s\n"
                 "  No FS N=%s p=%s" % (grids["FS"][0], grids["FS"][1],
                                        grids["No FS"][0], grids["No FS"][1]))
    n_list, p_list = grids["FS"]
    if not n_list or not p_list:
        sys.exit("Error: no data rows in %s" % args.fs)

    # Quick sanity check
    for label, d in data.items():
        for n in n_list:
            for p in p_list:
                count = len(d.get((n, p), {}).get("msea", []))
                if count == 0:
                    print("WARNING [%s]: no rows found for N=%d, p=%d" % (label, n, p),
                          file=sys.stderr)
                elif count != 300:
                    print("WARNING [%s]: expected 300 rows for N=%d, p=%d, got %d"
                          % (label, n, p, count), file=sys.stderr)

    table = build_table(data["FS"], data["No FS"], n_list, p_list,
                        args.label, args.caption)

    if args.out:
        with open(args.out, "w") as fh:
            fh.write(table + "\n")
        print("Table written to %s" % args.out)
    else:
        print(table)


if __name__ == "__main__":
    main()
