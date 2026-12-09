#!/bin/bash
#SBATCH -c 16
#SBATCH --mem=128gb
#SBATCH -J cdf

# Table 5 of the paper (Section 5.2, tab:gamlss): VS-k-NN with and without
# feature selection against GAMLSS on the conditional distribution.
#
# No array over scenarios: the DGP of Table 5 is scenario 12 alone,
# m(X) = exp(3*X1*X2) and sigma^2(X) = X3 + X4.
#
# The run is long. sim_cdf.py is resumable, so if SLURM kills it on the time
# limit, submit this very same script again and it continues from the rows
# already in the CSV. Do NOT delete the CSV between attempts -- that is the
# only record of the work already done.
#
# Requires R with the gamlss package reachable from rpy2. sim_cdf.py parses
# code/lasso/script.r before the loop starts, so a missing gamlss fails in
# the first seconds rather than hours in.

SCENARIO=${1:-12}
ALPHA=${2:-0.01}
OUTDIR=sim/cdf/data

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
# job siguiente dura 76 horas.
if ! "$CONDA_ENV/bin/R" --slave -e 'library(gamlss)' >/dev/null 2>&1; then
    echo "ERROR: el paquete gamlss no carga en ese R."
    echo "       conda install -n knnvs -c conda-forge r-gamlss"
    exit 1
fi
OUT="$OUTDIR/cdf_scenario_${SCENARIO}_${ALPHA}.csv"
if [ -f "$OUT" ]; then
    echo "resuming $OUT ($(( $(wc -l < "$OUT") - 1 )) rows present)"
fi
echo "scenario=$SCENARIO alpha=$ALPHA -> $OUT"
$PYTHON code/lasso/sim_cdf.py -s "$SCENARIO" -a "$ALPHA" -o "$OUTDIR"
