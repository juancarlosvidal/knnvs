#!/bin/bash
#SBATCH -c 16
#SBATCH --mem=128gb
#SBATCH -J cond12
#SBATCH --array=1-2

# Scenario 12 for the mean- and variance-estimation tables (Table B9).
#
# Two tasks, with and without feature selection, over the same grid as the
# large-p scenarios: n in {5k,10k,20k,50k,100k} x p in {10,25,50,100} x 300
# replicates. Same cost as lar_4, which is already done.
#
# Both scripts are resumable. The partial CSV is written in the SUBMISSION
# DIRECTORY and only moved into $OUTDIR once the whole grid is finished, so:
#
#   - if SLURM kills a task on the time limit, submit this same script again
#     and it continues from the rows already in the CSV;
#   - do NOT delete the partial CSV between attempts, it is the only record of
#     the work already done;
#   - a task whose CSV already sits in $OUTDIR is complete and is skipped.

declare -A JOB
JOB[1]="code/cond_12.py     cond12.csv"
JOB[2]="code/cond_12_no.py  cond12_no.csv"

read -r SCRIPT OUTFILE <<< "${JOB[$SLURM_ARRAY_TASK_ID]}"
OUTDIR=sim/cond/data
mkdir -p "$OUTDIR"

if [ -f "$OUTDIR/$OUTFILE" ]; then
    echo "task=$SLURM_ARRAY_TASK_ID $OUTDIR/$OUTFILE already complete, skipping"
    exit 0
fi
if [ -f "$OUTFILE" ]; then
    echo "task=$SLURM_ARRAY_TASK_ID resuming $OUTFILE ($(python3 -c "
import csv,sys
print(sum(1 for _ in csv.reader(open('$OUTFILE'))) - 1)" 2>/dev/null) rows present)"
fi

PYTHON=/mnt/beegfs/home/juan.vidal/miniforge3/envs/knnvs/bin/python3.8
echo "task=$SLURM_ARRAY_TASK_ID script=$SCRIPT -> $OUTDIR/$OUTFILE"
$PYTHON "$SCRIPT" && mv "$OUTFILE" "$OUTDIR/"
