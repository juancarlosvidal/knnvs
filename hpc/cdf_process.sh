#!/bin/bash
#SBATCH -c 16
#SBATCH --mem=128gb
#SBATCH -J cdf
#SBATCH --array=1-20%8

# Table 5 of the paper (Section 5.2, tab:gamlss): VS-k-NN with and without
# feature selection against GAMLSS on the conditional distribution.
#
# No array over scenarios: the DGP of Table 5 is scenario 12 alone,
# m(X) = exp(3*X1*X2) and sigma^2(X) = X3 + X4. The array is over the (n, p)
# grid instead, one cell per task.
#
# Why one task per cell, and why B varies by row
# ---------------------------------------------
# This ran first as a single serial process over the full 20-cell grid and
# could not have finished. Almost all of the cost is one rung of the GAMLSS
# hierarchy: fitting a model with pb() smoothers. Measured at n=8000, a
# replicate takes 59.0 s with that rung and 2.68 s without it, and the fit
# alone (as opposed to predicting on the test set) is 36.4 s of it. The cost
# grows as ~n^1.71, which puts one replicate at 0.87 h at n=50000 and 2.85 h
# at n=100000 of cluster time, so 300 replicates there would be 262 h and
# 856 h against a 196 h wall.
#
# The fix is fewer replicates where a replicate is expensive, which costs less
# accuracy than it looks like: the standard error goes with 1/sqrt(B), not 1/B,
# and the per-replicate noise falls with n (measured CV 7.2%, 5.8%, 5.6% at
# n = 5000, 10000, 20000). The resulting relative standard error is nearly flat
# across the table,
#
#     n       5000    10000   20000   50000   100000
#     B        300      300     300     200       60
#     h/cell   6.3     17.8    55.7   174.9    171.1
#     SE      0.42%   0.33%   0.32%   0.37%    0.65%
#
# so every cell fits in one wall window with no resubmission chain, and the
# whole remaining grid is ~7 days of wall clock with the cells in parallel.
# Table 5 must state that B varies by row.
#
# One cell per task also means one CSV per cell: two cells appending to the
# same file would interleave their rows, and resume_csv maps a row count to a
# position in the grid, so it would resume the wrong cell. The rows written by
# the original serial run are split into that layout by
#     python3 code/split_cdf_cells.py sim/cdf/data/cdf_scenario_12_0.01.csv
#
# Still resumable. If SLURM kills a task on the time limit, submit this script
# again and each task continues from the rows already in its own CSV. Do NOT
# delete the CSVs between attempts -- they are the only record of the work
# already done.
#
# Requires R with the gamlss package reachable from rpy2. sim_cdf.py parses
# code/lasso/script.r before the loop starts, so a missing gamlss fails in
# the first seconds rather than hours in.

SCENARIO=${1:-12}
ALPHA=${2:-0.01}
OUTDIR=sim/cdf/data

# The grid this array covers. Must be a subset of sim_config() in sim_cdf.py;
# the script rejects a value that is not in the scenario's own grid.
N_LIST=(5000 10000 20000 50000 100000)
P_LIST=(10 25 50 100)
# Replicates per n, index for index with N_LIST. See the table above.
B_LIST=(300 300 300 200 60)

# Memory: the n>=50000 cells fit a gamlss with pb() smoothers over that many
# rows, and the LASSO runs already hit OOM at n=100000 against --mem=128gb
# (real MaxRSS 123-126 GB). #SBATCH --mem cannot vary per array task, so submit
# the big half with an override, which beats reserving 250 GB for all 20:
#
#     sbatch --array=1-12  hpc/cdf_process.sh                  # n <= 20000
#     sbatch --array=13-20 --mem=250gb hpc/cdf_process.sh      # n >= 50000
#
# Only hpc-fat1 (1027 GB), gpu5/6 (375 GB) and gpu3/4 (253 GB) can host 250gb.
#
# Before committing the ~570 h of the n=100000 block, calibrate the cost model,
# which is fitted on n <= 8000 and extrapolated twelve-fold. One replicate:
#
#     sbatch --mem=250gb hpc/cdf_process.sh 12 0.01 100000 10 1
#
# That replicate is not thrown away: it lands in that cell's CSV as replicate
# 0 and the full task resumes from it.

# Cell from the array index, or from arguments 3 and 4 for a single manual run.
# Argument 5 overrides the replicate count, for calibration runs.
if [ -n "$3" ] && [ -n "$4" ]; then
    CELL_N=$3
    CELL_P=$4
    CELL_B=$5
    if [ -z "$CELL_B" ]; then
        for _i in "${!N_LIST[@]}"; do
            [ "${N_LIST[$_i]}" = "$CELL_N" ] && CELL_B=${B_LIST[$_i]}
        done
    fi
    if [ -z "$CELL_B" ]; then
        echo "ERROR: n=$CELL_N no esta en N_LIST y no diste B como argumento 5"
        exit 1
    fi
elif [ -n "$SLURM_ARRAY_TASK_ID" ]; then
    _idx=$((SLURM_ARRAY_TASK_ID - 1))
    CELL_N=${N_LIST[$((_idx / ${#P_LIST[@]}))]}
    CELL_P=${P_LIST[$((_idx % ${#P_LIST[@]}))]}
    CELL_B=${B_LIST[$((_idx / ${#P_LIST[@]}))]}
    if [ -z "$CELL_N" ] || [ -z "$CELL_P" ]; then
        echo "ERROR: el indice $SLURM_ARRAY_TASK_ID se sale de la rejilla"
        echo "       (${#N_LIST[@]} x ${#P_LIST[@]} = $(( ${#N_LIST[@]} * ${#P_LIST[@]} )) celdas)"
        exit 1
    fi
else
    echo "ERROR: sin SLURM_ARRAY_TASK_ID. Mandalo como array:"
    echo "       sbatch hpc/cdf_process.sh"
    echo "       o una celda suelta:  sbatch hpc/cdf_process.sh 12 0.01 20000 50"
    exit 1
fi

mkdir -p "$OUTDIR"

CONDA_ENV=/mnt/beegfs/home/juan.vidal/miniforge3/envs/knnvs
PYTHON=$CONDA_ENV/bin/python3.8

# rpy2 necesita R_HOME, y quien lo fija es el hook de activacion de conda del
# entorno. Aqui se llama al python por ruta absoluta y nunca se activa el
# entorno, asi que el hook no corre y rpy2 muere al importarse con
#     ValueError: openrlib.R_HOME cannot be None.
# en los primeros segundos. Lo fijamos a mano. LD_LIBRARY_PATH va detras porque
# sin libR.so en la ruta el import falla igual, solo con otro mensaje.
if [ ! -x "$CONDA_ENV/bin/R" ]; then
    echo "ERROR: no hay R en $CONDA_ENV/bin/R. rpy2 no puede arrancar."
    echo "       Instalalo en el entorno:  conda install -n knnvs -c conda-forge r-base r-gamlss"
    exit 1
fi
# Locale fijo a C. En el nodo de arranque R suelta siete avisos de
# "Setting LC_CTYPE failed" porque hereda un locale que no existe ahi, y en C
# el separador decimal es el punto, que es justo lo que el CSV necesita.
export LC_ALL=C

export R_HOME=$("$CONDA_ENV/bin/R" RHOME)
export LD_LIBRARY_PATH="$R_HOME/lib:$LD_LIBRARY_PATH"
echo "R_HOME=$R_HOME"

# Comprobacion previa de gamlss. sim_cdf.py parsea script.R al arrancar, pero
# un fallo ahi sale como un volcado de rpy2 ilegible. Este chequeo tarda unos
# segundos y convierte el problema en una linea clara, que importa cuando el
# job siguiente dura unas 56 horas (coste medido de una celda a n=20000).
if ! "$CONDA_ENV/bin/R" --slave -e 'library(gamlss)' >/dev/null 2>&1; then
    echo "ERROR: el paquete gamlss no carga en ese R."
    echo "       conda install -n knnvs -c conda-forge r-gamlss"
    exit 1
fi
OUT="$OUTDIR/cdf_scenario_${SCENARIO}_${ALPHA}_n${CELL_N}_p${CELL_P}.csv"
# wc -l is valid here and only here: unlike the lasso CSVs, which embed numpy
# p-value reprs with newlines inside a field, every column of this one is a
# scalar, so a line is a row.
if [ -f "$OUT" ]; then
    echo "resuming $OUT ($(( $(wc -l < "$OUT") - 1 )) of $CELL_B rows present)"
fi
echo "scenario=$SCENARIO alpha=$ALPHA n=$CELL_N p=$CELL_P B=$CELL_B -> $OUT"
$PYTHON code/lasso/sim_cdf.py -s "$SCENARIO" -a "$ALPHA" -o "$OUTDIR" \
        -N "$CELL_N" -P "$CELL_P" -B "$CELL_B"
