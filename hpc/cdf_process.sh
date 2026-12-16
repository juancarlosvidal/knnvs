#!/bin/bash
#SBATCH -c 2
#SBATCH --mem=32gb
#SBATCH -J cdf

# No #SBATCH --array here on purpose. A header array applies to every
# submission of this script, including the single-cell form with explicit
# arguments, which then submits the whole array with every task computing the
# same cell into the same file. Pass the range on the command line instead:
#
#     sbatch --qos=small --array=1-64 hpc/cdf_process.sh
#
# -c 2, not 16. The work is single threaded: the replicate loop measured 99.6%
# of one core, so 16 reserved 15 cores it never used. That was not merely
# wasteful, it was the reason the run was stuck at about ten concurrent tasks:
# the small QOS caps a job at cpu=6, so asking for 16 locked us out of the only
# generous queue on the cluster and left only regular (10 running) and large
# (2). With -c 2 the job fits small, which allows 400 running jobs, 144 h of
# wall and no memory cap of its own (MaxTRES cpu=6,node=2; MaxTRESPU cpu=400),
# so all 44 tasks run at once and the grid finishes in about the time of its
# longest task. Thread counts are pinned below to keep that promise honest.

# Table 5 of the paper (Section 5.2, tab:gamlss): VS-k-NN with and without
# feature selection against GAMLSS on the conditional distribution.
#
# No array over scenarios: the DGP of Table 5 is scenario 12 alone,
# m(X) = exp(3*X1*X2) and sigma^2(X) = X3 + X4. The array is over the (n, p)
# grid instead, one cell per task.
#
# Why one task per shard, and why B = 50
# -------------------------------------
# This ran first as a single serial process over the whole 20-cell grid and
# could not have finished. Almost all of the cost is one rung of the GAMLSS
# hierarchy, the fit of a model with pb() smoothers: measured at n=8000, a
# replicate takes 59.0 s with that rung and 2.68 s without it, and the fit
# itself is 36.4 s of that. The cost grows as ~n^1.71, so one replicate costs
# about 0.87 h at n=50000 and 2.85 h at n=100000 of cluster time. At B = 300
# the table would be ~4800 cluster hours.
#
# B = 50 instead of the paper's 300, which is not an appeal to gamlss being
# slow but a checked claim: the n <= 20000 cells were first computed at
# B = 300, so the two can be compared directly. Of the 63 values the table
# prints at four decimals, 72% are unchanged at B = 50 and none moves by more
# than 0.0002. Of the 21 pairs of methods, 20 are separated at t >= 3 with
# B <= 10; the only one needing more is ECDF2 vs NCDF2, the two variants
# without feature selection, which differ by about 27 times less than the
# table's main effect and carry no claim in the text. B = 50 is also the
# largest uniform B whose biggest cell still fits one 196 h wall window:
# 142.6 h at n=100000, where B = 70 would be 199.6 h.
#
# Sharding, and why the counts are uneven. Cost per replicate was measured,
# not guessed: two single-replicate calibration jobs on the cluster gave 341 s
# at (n=50000, p=10) and 1645 s at (n=100000, p=10), fixing the exponent in n
# at 2.27, and a local sweep at n=8000 gave 61.7 s, 142.2 s and 394.8 s at
# p=25, 50 and 100, fixing the exponent in p at 1.34. The grid is therefore
# wildly uneven: a cell costs 0.03 h at (5000, 10) and 500 h at (100000, 100),
# a factor of 17000. One task per cell would put that 500 h cell alone on the
# critical path, far past any wall. The counts below size each cell's shards
# so that no task runs much past 20 h, which with the 400 slots of the small
# QOS makes the whole grid about a day of wall clock rather than a week.
#
# Sharding is only sound because each replicate is seeded from
# (scenario, n, p, i), so shards compute different data and their union is
# exactly what one serial run would write -- verified, not assumed. Join them
# with
#     python3 code/merge_cdf_shards.py --expect 50 sim/cdf/data
#
# Memory: 32gb against a measured MaxRSS of 1.8 GB at (50000, 10) and 4.8 GB
# at (100000, 10). The earlier 128gb, and the 250gb used for calibration, were
# both wrong by more than an order of magnitude and restricted the job to the
# three or four fat nodes for no reason. The p=100 cells were not measured and
# fit a hundred smoothers rather than ten, so check MaxRSS on the first of
# those tasks before trusting this number for the rest.
#
# Resumable, and now exactly so: a task killed on the time limit continues
# from the rows in its own shard and reproduces an uninterrupted run row for
# row. Do NOT delete the CSVs between attempts.
#
# Requires R with the gamlss package reachable from rpy2. sim_cdf.py parses
# code/lasso/script.r before the loop starts, so a missing gamlss fails in
# the first seconds rather than hours in.

SCENARIO=${1:-12}
ALPHA=${2:-0.01}
OUTDIR=sim/cdf/data

# Replicates per cell, uniform across the table. See above.
B=50

# The grid this array covers. Must be a subset of sim_config() in sim_cdf.py;
# the script rejects a value that is not in the scenario's own grid.
N_LIST=(5000 10000 20000 50000 100000)
P_LIST=(10 25 50 100)
# Shards per cell, one entry per (n, p) in the order the task table is built:
# n slowest, p fastest. Sized from the measured cost so that no task runs much
# past 20 h. Raise any of them to use more machines; the merge step does not
# care how many, and a cell whose count changes only needs its own shards
# recomputed. The commented column is the cell's cost in hours at B=50.
SHARDS=(
#   p=10  p=25  p=50  p=100
     1     1     1     1      # n=5000      0.0   0.1   0.2   0.6
     1     1     1     1      # n=10000     0.1   0.4   1.1   2.7
     1     1     1     1      # n=20000     0.6   2.0   5.1  12.9
     1     1     3     6      # n=50000     4.7  16.2  40.9 103.6
     2     4    10    25      # n=100000   22.8  78.0 197.4 499.8
)

# The flat task table, built the same way on every task so the index means the
# same thing everywhere. Order: n slowest, then p, then shard, which puts the
# cheap cells first and lets the memory-hungry half be submitted separately.
TASK_N=(); TASK_P=(); TASK_LO=(); TASK_HI=()
for _i in "${!N_LIST[@]}"; do
    _n=${N_LIST[$_i]}
    for _j in "${!P_LIST[@]}"; do
        _p=${P_LIST[$_j]}
        _k=${SHARDS[$(( _i * ${#P_LIST[@]} + _j ))]}
        if [ -z "$_k" ] || [ "$_k" -lt 1 ]; then
            echo "ERROR: SHARDS no tiene entrada para n=$_n p=$_p"
            echo "       Necesita ${#N_LIST[@]} x ${#P_LIST[@]} entradas."
            exit 1
        fi
        for (( _s = 0; _s < _k; _s++ )); do
            TASK_N+=("$_n")
            TASK_P+=("$_p")
            TASK_LO+=("$(( _s * B / _k ))")
            TASK_HI+=("$(( (_s + 1) * B / _k ))")
        done
    done
done
N_TASKS=${#TASK_N[@]}

# Memory: the n>=50000 cells fit a gamlss with pb() smoothers over that many
# rows, and the LASSO runs already hit OOM at n=100000 against --mem=128gb
# (real MaxRSS 123-126 GB). #SBATCH --mem cannot vary per array task, so submit
# the cheap half and the big half separately rather than reserving 250 GB for
# all 44 tasks:
#
#     sbatch --qos=small --array=1-64 hpc/cdf_process.sh
#
# One submission is enough now that 32gb fits any node and the small QOS takes
# 400 running and 800 submitted. Run "hpc/cdf_process.sh --list" on the login
# node first to print the task table.
#
# A single replicate of any cell, for calibration, costs nothing and is not
# thrown away: it lands in that shard as replicate 0 and the task resumes from
# it. The p=100 cells have not been timed on the cluster, so
#
#     sbatch --qos=small hpc/cdf_process.sh 12 0.01 100000 100 0 1
#
# is worth running before the rest: it is the most expensive cell by a wide
# margin and the only one whose cost rests on extrapolating the p exponent.

if [ "$1" = "--list" ]; then
    printf '%4s %9s %5s %12s %s\n' id n p replicas fichero
    for _t in "${!TASK_N[@]}"; do
        printf '%4d %9d %5d %5d-%-6d cdf_scenario_12_0.01_n%d_p%d_r%d-%d.csv\n' \
            $(( _t + 1 )) "${TASK_N[$_t]}" "${TASK_P[$_t]}" \
            "${TASK_LO[$_t]}" "${TASK_HI[$_t]}" \
            "${TASK_N[$_t]}" "${TASK_P[$_t]}" "${TASK_LO[$_t]}" "${TASK_HI[$_t]}"
    done
    echo "total: $N_TASKS tareas"
    exit 0
fi

# Cell and replicate range from the array index, or from arguments 3 to 6 for
# a single manual run: n, p, rep-start, rep-end.
if [ -n "$3" ] && [ -n "$4" ]; then
    if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
        echo "ERROR: celda explicita ($3, $4) dentro de un array."
        echo "       Las tareas calcularian todas la misma celda en el mismo"
        echo "       fichero. Manda una sola:  sbatch hpc/cdf_process.sh $*"
        exit 1
    fi
    CELL_N=$3
    CELL_P=$4
    CELL_LO=${5:-0}
    CELL_HI=${6:-$B}
elif [ -n "$SLURM_ARRAY_TASK_ID" ]; then
    _idx=$(( SLURM_ARRAY_TASK_ID - 1 ))
    if [ "$_idx" -lt 0 ] || [ "$_idx" -ge "$N_TASKS" ]; then
        echo "ERROR: el indice $SLURM_ARRAY_TASK_ID se sale de la tabla de $N_TASKS tareas"
        exit 1
    fi
    CELL_N=${TASK_N[$_idx]}
    CELL_P=${TASK_P[$_idx]}
    CELL_LO=${TASK_LO[$_idx]}
    CELL_HI=${TASK_HI[$_idx]}
else
    echo "ERROR: sin SLURM_ARRAY_TASK_ID. Mandalo como array:"
    echo "       sbatch hpc/cdf_process.sh"
    echo "   o una celda suelta:  sbatch hpc/cdf_process.sh 12 0.01 20000 50"
    echo "   o ve la tabla:       hpc/cdf_process.sh --list"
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

# One thread, to match -c 2. R's linear algebra can otherwise spawn a thread
# per core of the host, which the cgroup then throttles: the job gets slower,
# not faster, and the timings stop being comparable between nodes.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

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
OUT="$OUTDIR/cdf_scenario_${SCENARIO}_${ALPHA}_n${CELL_N}_p${CELL_P}_r${CELL_LO}-${CELL_HI}.csv"
# wc -l is valid here and only here: unlike the lasso CSVs, which embed numpy
# p-value reprs with newlines inside a field, every column of this one is a
# scalar, so a line is a row.
if [ -f "$OUT" ]; then
    echo "resuming $OUT ($(( $(wc -l < "$OUT") - 1 )) of $(( CELL_HI - CELL_LO )) rows present)"
fi
echo "scenario=$SCENARIO alpha=$ALPHA n=$CELL_N p=$CELL_P B=$B reps=[$CELL_LO,$CELL_HI) -> $OUT"
$PYTHON code/lasso/sim_cdf.py -s "$SCENARIO" -a "$ALPHA" -o "$OUTDIR" \
        -N "$CELL_N" -P "$CELL_P" -B "$B" \
        --rep-start "$CELL_LO" --rep-end "$CELL_HI"
