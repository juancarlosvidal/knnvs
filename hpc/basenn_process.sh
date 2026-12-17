#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=16gb
#SBATCH -J basenn

# No #SBATCH --array here on purpose, for the reason that cost us a job in the
# Table 5 runs: a header array applies to *every* submission of the script,
# including the single-cell form with explicit arguments, which then submits
# the whole array with every task computing the same cell into the same file.
# Pass the range on the command line instead:
#
#     sbatch --qos=small --array=1-80 hpc/basenn_process.sh
#
# Print the task table first, on the login node:
#
#     bash hpc/basenn_process.sh --list

# Base-learner comparison for Reviewer 2 (code/run_basenn.py).
#
# Three arms -- plain k-NN, weighted k-NN (Mack, 1980) and two-scale
# distributional NN (Demirkaya et al., JASA 2024) -- inside one and the same
# four-fold pipeline, sharing the selection step, the fold layout and the
# candidate grid. The reviewer asked for a head-to-head against WNN and TDNN;
# that comparison is not well posed, because both estimate a mean while the
# object here is the pair (m, sigma^2) plus the selection test. Swapping the
# base learner inside the pipeline answers what the reviewer is actually
# worried about: whether the contribution is the base learner or the scheme
# around it.
#
# Sizing, from measurements rather than guesses
# ---------------------------------------------
# Fitted on ten measured cells, two of them the expensive ones run directly:
#     t = 3.72e-8 * n^1.82 * p^0.21   seconds per arm per replicate.
# The exponent in n is near 2 because the leave-one-out step holds a neighbour
# matrix of n_fold by k_max, and both grow with n. An earlier fit on the cheap
# cells alone gave n^1.70 and underestimated the largest cell by 58%, which is
# why the two big cells were measured rather than extrapolated.
#
# The model still runs about 12% low at the top, so the worst cell is taken
# from its measurement and not from the fit: (scenario 10, n=100000, p=100)
# took 139.1 s per arm per replicate, hence about 35 h for three arms at
# B = 300. That is a fourfold margin on the 144 h wall of the small QOS, so no
# cell needs sharding -- unlike Table 5, whose grid spanned a factor of 17000
# against this one's 500. One task per (scenario, n, p) cell, 80 tasks.
#
# Whole design: ~490 core-hours, about half what Table 5 cost. With all 80
# tasks resident it finishes in roughly the time of its longest task.
#
# The n grid runs to 100000 so that it matches the published mean and variance
# tables exactly. Stopping at 50000 would have cost 129 core-hours instead,
# but Reviewer 1 already objected that the paper's tables disagreed with each
# other on how much was run, and a comparison table on a shorter grid than the
# tables it is compared against invites the same objection again.
#
# B = 300, not the 100 a pilot would need. Reviewer 1 complained that the
# replication counts in the paper did not match the scripts or the data, so a
# new table at a different B would re-open exactly that point. 300 matches
# every other table in the paper and costs 490 core-hours instead of 163.
#
# -c 4 and --mem=16gb
# ------------------
# FAISS parallelises the neighbour search: the largest cell measured 763.5 s
# of CPU against 418.3 s of wall, so there is real work for more than one
# thread but not for many. The small QOS caps a job at cpu=6 and a user at
# cpu=400 in total, so -c 4 both fits the queue and leaves all 80 tasks
# resident at once (80 x 4 = 320). Threads are pinned to 4 below so the job
# uses what it reserved and no more; left unpinned, FAISS spawns a thread per
# core of the host and the cgroup throttles it, which makes the job slower and
# the timings incomparable between nodes.
#
# 16gb against a measured MaxRSS of 9.25 GB at (100000, 100), the largest
# cell; (50000, 100) used 3.4 GB. Memory is dominated by the leave-one-out
# neighbour matrix and so grows roughly with n^2, which is why the 8gb that
# suited a grid stopping at 50000 had to go up when n=100000 was added.
# Reserving much more would restrict the job to the fat nodes for nothing,
# which is what kept the earlier runs down to a handful of concurrent tasks.
#
# Resumable. run_basenn.py records which (arm, n, p, replicate) rows a file
# already holds and skips them, discarding an unterminated final line, so a
# task killed on the wall continues rather than duplicating. Do NOT delete the
# CSVs between attempts.
#
# No R, unlike the Table 5 runner: nothing here goes through rpy2.

OUTDIR=${OUTDIR:-sim/basenn/data}
B=${B:-300}
ALPHA=${ALPHA:-0.01}

# The grid. Scenario order: one from each regime of Section 5.1 plus the
# conditional-distribution design, so the comparison spans the paper rather
# than one corner of it. Each scenario keeps its own p grid, the same one the
# published runs use; they must match SCENARIOS in run_basenn.py, which
# rejects a p outside the scenario's grid.
SC_LIST=(3 6 10 12)
P_3=(3 10 20 25)
P_6=(5 10 20 50)
P_10=(10 25 50 100)
P_12=(10 25 50 100)
N_LIST=(5000 10000 20000 50000 100000)

# Flat task table, built identically on every task so an index means the same
# thing everywhere. Order: scenario, then n, then p.
TASK_S=(); TASK_N=(); TASK_P=()
for _sc in "${SC_LIST[@]}"; do
    eval "_ps=(\"\${P_${_sc}[@]}\")"
    if [ "${#_ps[@]}" -eq 0 ]; then
        echo "ERROR: no hay rejilla de p para el escenario $_sc (falta P_${_sc})"
        exit 1
    fi
    for _n in "${N_LIST[@]}"; do
        for _p in "${_ps[@]}"; do
            TASK_S+=("$_sc"); TASK_N+=("$_n"); TASK_P+=("$_p")
        done
    done
done
N_TASKS=${#TASK_S[@]}

if [ "$1" = "--list" ]; then
    printf '%4s %9s %9s %6s  %s\n' id escenario n p fichero
    for _t in "${!TASK_S[@]}"; do
        printf '%4d %9d %9d %6d  basenn_s%d_n%d_p%d_r0-%d.csv\n' \
            $(( _t + 1 )) "${TASK_S[$_t]}" "${TASK_N[$_t]}" "${TASK_P[$_t]}" \
            "${TASK_S[$_t]}" "${TASK_N[$_t]}" "${TASK_P[$_t]}" "$B"
    done
    echo "total: $N_TASKS tareas, B=$B replicas, 3 brazos"
    echo "lanzar:  sbatch --qos=small --array=1-$N_TASKS hpc/basenn_process.sh"
    exit 0
fi

# Cell from the array index, or from arguments 1 to 3 for a single manual run:
# scenario, n, p.
if [ -n "$1" ] && [ -n "$2" ] && [ -n "$3" ]; then
    if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
        echo "ERROR: celda explicita ($1, $2, $3) dentro de un array."
        echo "       Las tareas calcularian todas la misma celda en el mismo"
        echo "       fichero. Manda una sola:  sbatch hpc/basenn_process.sh $*"
        exit 1
    fi
    CELL_S=$1; CELL_N=$2; CELL_P=$3
elif [ -n "$SLURM_ARRAY_TASK_ID" ]; then
    _idx=$(( SLURM_ARRAY_TASK_ID - 1 ))
    if [ "$_idx" -lt 0 ] || [ "$_idx" -ge "$N_TASKS" ]; then
        echo "ERROR: el indice $SLURM_ARRAY_TASK_ID se sale de la tabla de $N_TASKS tareas"
        exit 1
    fi
    CELL_S=${TASK_S[$_idx]}; CELL_N=${TASK_N[$_idx]}; CELL_P=${TASK_P[$_idx]}
else
    echo "ERROR: sin SLURM_ARRAY_TASK_ID. Mandalo como array:"
    echo "       sbatch --qos=small --array=1-$N_TASKS hpc/basenn_process.sh"
    echo "   o una celda suelta:  sbatch hpc/basenn_process.sh 10 20000 50"
    echo "   o ve la tabla:       bash hpc/basenn_process.sh --list"
    exit 1
fi

mkdir -p "$OUTDIR"

CONDA_ENV=/mnt/beegfs/home/juan.vidal/miniforge3/envs/knnvs
PYTHON=$CONDA_ENV/bin/python3.8
if [ ! -x "$PYTHON" ]; then
    echo "ERROR: no hay python en $PYTHON"
    exit 1
fi

# Match the reservation: see the -c 4 note above.
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export LC_ALL=C

OUT="$OUTDIR/basenn_s${CELL_S}_n${CELL_N}_p${CELL_P}_r0-${B}.csv"
if [ -f "$OUT" ]; then
    echo "existe $OUT; run_basenn.py reanudara desde las filas que ya tenga"
fi
echo "escenario=$CELL_S n=$CELL_N p=$CELL_P B=$B alpha=$ALPHA -> $OUT"

$PYTHON code/run_basenn.py -s "$CELL_S" -N "$CELL_N" -P "$CELL_P" \
        -r "$B" -a "$ALPHA" --outdir "$OUTDIR"
