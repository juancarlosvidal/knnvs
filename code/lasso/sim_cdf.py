import math
import argparse
import hashlib
import os
import sys

import logging
import csv

import random
import numpy as np
import pandas as pd
from scipy.stats import norm

from rpy2.robjects import StrVector
from rpy2.robjects import numpy2ri
from rpy2.robjects import pandas2ri
from rpy2.robjects.packages import SignatureTranslatedAnonymousPackage
from rpy2.robjects.conversion import localconverter
import rpy2.rinterface_lib.callbacks

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from knnvs import initialize_knn, no_initialize_knn
from sim_utils import resume_csv


logging.basicConfig(format='%(message)s', level=logging.INFO)

# Store the original R output and message handlers
original_writeconsole = rpy2.rinterface_lib.callbacks.consolewrite_print
original_writeconsole_warnerror = rpy2.rinterface_lib.callbacks.consolewrite_warnerror
original_writeconsole_flush = rpy2.rinterface_lib.callbacks.consoleflush


# Custom function to suppress output
def suppress_r_output(text):
    pass


# Redirect the R console output and messages to the custom suppress function
rpy2.rinterface_lib.callbacks.consolewrite_print = suppress_r_output
rpy2.rinterface_lib.callbacks.consolewrite_warnerror = suppress_r_output
rpy2.rinterface_lib.callbacks.consoleflush = suppress_r_output
rpy2.rinterface_lib.callbacks.consolewrite_message = suppress_r_output


def sim_scenario(z, scenario):
    if scenario == 1:
        f0 = 5 * np.sum(z[1:3])   # m: X2,X3         Sm={2,3}
        g0 = 1                    # sigma^2: const   Ssigma=empty
    elif scenario == 2:
        f0 = 0                    #                  Sm=empty
        g0 = 5 * z[0]             # sigma^2: X1      Ssigma={1}
    elif scenario == 3:
        f0 = 5 * np.sum(z[1:3])   # m: X2,X3         Sm={2,3}
        g0 = 5 * z[0]             # sigma^2: X1      Ssigma={1}
    elif scenario == 4:
        f0 = 5 * np.sum(z[0:3])   # m: X1,X2,X3      Sm={1,2,3}
        g0 = 1                    # sigma^2: const   Ssigma=empty
    elif scenario == 5:
        f0 = 0                    #                  Sm=empty
        g0 = 5 * np.sum(z[0:3])   # sigma^2: X1,X2,X3   Ssigma={1,2,3}
    elif scenario == 6:
        f0 = 5 * np.sum(z[0:2])   # m: X1,X2         Sm={1,2}
        g0 = 5 * np.sum(z[3:5])   # sigma^2: X4,X5   Ssigma={4,5}
    elif scenario == 7:
        f0 = 5 * np.sum(z[0:3])   # m: X1,X2,X3      Sm={1,2,3}
        g0 = 5 * np.sum(z[1:4])   # sigma^2: X2,X3,X4   Ssigma={2,3,4}
    elif scenario == 8:
        f0 = 5 * np.sum(z[0:7])   # m: X1..X7        Sm={1,...,7}
        g0 = 1                    # sigma^2: const   Ssigma=empty
    elif scenario == 9:
        f0 = 0                    #                  Sm=empty
        g0 = 5 * np.sum(z[0:7])   # sigma^2: X1..X7  Ssigma={1,...,7}
    elif scenario == 10:
        f0 = 5 * np.sum(z[0:5])   # m: X1..X5        Sm={1,2,3,4,5}
        g0 = 5 * np.sum(z[7:9])   # sigma^2: X8,X9   Ssigma={8,9}
    elif scenario == 11:
        # No aparece en la Tabla 1 (no se reporta). Se deja tal cual.
        f0 = 5 * np.sum(z[0:3])   # m: X1,X2,X3      Sm={1,2,3}
        g0 = 5 * np.sum(z[5:9])   # sigma^2: X6..X9  Ssigma={6,...,9}
    elif scenario == 12:
        # DGP de la Tabla 5 (sec. 5.2), no de la Tabla 1
        f0 = np.exp(3 * z[0] * z[1])   # m: exp(3*X1*X2)  (interaccion)
        g0 = z[2] + z[3]               # sigma^2: X3+X4
    else:
        f0 = 0
        g0 = 0
    return f0, g0


def sim_config(scenario):
    n0, p0 = [5000, 10000, 20000, 50000, 100000], [3, 10, 20, 25]
    if 4 <= scenario < 8:
        p0 = [5, 10, 20, 25]
    else:
        p0 = [10, 25, 50, 100]
    return n0, p0


# Where the CDFs are evaluated. The grid has to cover the support of Y for
# the scenario in hand. Points beyond it have both CDFs equal to 1 and add
# nothing but a larger divisor; points short of it leave a tail unmeasured.
# For scenario 12, m(x) = exp(3 x1 x2) ranges over [1, e^3] = [1, 20.1] and
# sigma over [0, sqrt(2)], so [-7, 28] clears the support by about 5 sigma on
# each side. The old grid [-2, 100] did both things wrong at once: it stopped
# short of the left tail, which reaches -4.6, and ran to 100, where 74% of its
# points contributed exactly zero and divided every reported MSE by ~3.8.
#
# A scenario with no entry here falls back to the wide grid. That is safe but
# dilutes the metric, so add an entry before reading much into its numbers.
Z_RANGE = {12: (-7.0, 28.0)}
Z_RANGE_DEFAULT = (-2.0, 100.0)
Z_POINTS = 1000


# True active variables per scenario, under the column names that
# data.frame(x) produces in R (X1 ... Xp). Used only for the oracle-support
# rung of the GAMLSS hierarchy; a scenario absent from here skips that rung.
ORACLE_SUPPORT = {
    12: (["X1", "X2"], ["X3", "X4"]),   # m = exp(3 X1 X2), sigma^2 = X3 + X4
}


def fit_or_none(fn, *args):
    """Fit one gamlss variant, or None if it will not fit.

    A variant that fails to converge must not take the replicate down with
    it. The row is still written, with nan in that one column, so the other
    rungs of the hierarchy and the k-NN columns are not lost.
    """
    try:
        return fn(*args)
    except Exception as exc:                     # rpy2 surfaces R errors here
        logging.warning("gamlss variant failed to fit: %s", exc)
        return None


# How many test points are evaluated per batch. The CDFs are computed for a
# whole block at once; the block only bounds peak memory, because
# predict_ecdf materialises a (block, k) neighbour matrix and k is a fraction
# of the fold, so it reaches a few thousand at the larger n.
TEST_BLOCK = 500


def true_cdf_block(x_block, z, scenario):
    """Exact N(m(x), sigma^2(x)) CDF at z, for every row of x_block."""
    mu = np.empty(len(x_block))
    sd = np.empty(len(x_block))
    for i, xi in enumerate(x_block):
        f0, g0 = sim_scenario(xi, scenario)
        mu[i] = f0
        sd[i] = math.sqrt(g0)
    return norm.cdf((z[None, :] - mu[:, None]) / sd[:, None])


def fitted_normal_cdf(mu, var, z):
    """Plug-in normal CDF from fitted mean and variance vectors."""
    sd = np.sqrt(np.clip(var, 1e-12, None))
    return norm.cdf((z[None, :] - mu[:, None]) / sd[:, None])


def replicate_seed(scenario, n, d, i):
    """A 32-bit seed for one replicate, from its coordinates.

    Seeding per replicate rather than once per process is what makes the run
    shardable: a replicate's data depend only on (scenario, n, p, i), so any
    subset of the replicates can be computed by any process, in any order, and
    the union is exactly what one serial run would have produced. Seeding per
    cell instead would make every shard of a cell compute the same data.

    Hashed rather than arithmetic. Seeds like s*10**6 + i are adjacent integers,
    and adjacent seeds are a known way to get correlated streams out of the
    Mersenne Twister; a digest spreads them over the whole 32-bit range.
    """
    key = '%d-%d-%d-%d' % (scenario, n, d, i)
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], 'big')


def simulate(n, d, scenario):
    x = np.random.uniform(0, 1, (n, d)).astype('float32')
    eps = np.random.standard_normal(n)
    y = np.zeros(n).astype('float32')
    for j in range(n):
        f0, g0 = sim_scenario(x[j], scenario)
        y[j] = f0 + math.sqrt(g0) * eps[j]
    return x, y


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Table 5 (conditional distribution) MSE generator')
    parser.add_argument('-s', '--scenario', default="12", type=int, help='Simulation scenario')
    parser.add_argument('-a', '--alpha', default="0.05", type=float, help='alpha')
    parser.add_argument('-o', '--output-dir', default=".", type=str,
                        help='Directory where the CSV will be saved (default: current directory)')
    # One cell of the (n, p) grid per process. The whole grid in a single
    # serial process cannot finish: fitting a gamlss with pb() smoothers costs
    # ~n^1.71 per replicate (measured), so the large-n cells each exceed the
    # cluster's wall on their own and the grid runs to thousands of hours.
    # Restricting the grid here lets one SLURM array task own one cell, with
    # its own resumable CSV, so the cells run in parallel instead of in
    # sequence. Without these flags the behaviour is exactly as before.
    # Replicates per cell. The paper's B = 300 is affordable up to n = 20000;
    # beyond it a replicate costs ~0.9 h (n=50000) and ~2.9 h (n=100000) of
    # cluster time, so the large cells run with fewer. Because the per-replicate
    # noise falls with n (measured CV 7.2%, 5.8%, 5.6% at n = 5000, 10000,
    # 20000), B = 200 at n = 50000 gives a relative standard error of 0.37%,
    # slightly better than B = 300 at n = 5000 (0.42%); B = 60 at n = 100000
    # gives 0.65%. The table has to state that B varies by row.
    parser.add_argument('-B', '--n-sims', type=int, default=300,
                        help='Monte Carlo replicates per (n, p) cell (default: 300)')
    parser.add_argument('-N', '--n', type=int, default=None,
                        help='Run only this sample size instead of the whole n grid')
    parser.add_argument('-P', '--p', type=int, default=None,
                        help='Run only this dimension instead of the whole p grid')
    # Replicate sharding, so one cell can be spread over several machines.
    # Each replicate is seeded from (scenario, n, p, i), so any subset of the
    # replicates can be computed by any process, in any order, and the union is
    # exactly what one serial run would have produced. Without that, shards of
    # a cell would all start from the same stream and compute the same data.
    parser.add_argument('--rep-start', type=int, default=None,
                        help='First replicate index of this shard (inclusive)')
    parser.add_argument('--rep-end', type=int, default=None,
                        help='Last replicate index of this shard (exclusive)')
    args = parser.parse_args()

    _scenario = args.scenario
    _alpha = args.alpha
    _output_dir = args.output_dir
    os.makedirs(_output_dir, exist_ok=True)

    random.seed(1)
    np.random.seed(1)

    # Enable the automatic conversion between NumPy and R objects
    numpy2ri.activate()
    # Enable the automatic conversion between Pandas and R objects
    pandas2ri.activate()

    # Read the file with the R code snippet. Resolved against this file's
    # directory, not the working directory: the SLURM launchers run from the
    # repository root, where './script.R' does not exist. The name is
    # script.R with a capital R: macOS would accept either, Linux would
    # not, and the cluster is Linux.
    _script_r = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'script.R')
    with open(_script_r, 'r') as f:
        string = f.read()
    # Parse using STAP
    r_package = SignatureTranslatedAnonymousPackage(string, "my_package")

    _n_sims = args.n_sims  # Monte Carlo replicates (paper: B = 300 up to n = 20000)
    _n_test = 5000         # Independent test set size (paper: Dtest = 5000)
    _n_list, _p_list = sim_config(_scenario)
    # A requested value absent from the scenario's grid is a typo in the
    # launcher, not a new cell: failing here beats silently producing a CSV
    # nobody expects.
    if args.n is not None:
        if args.n not in _n_list:
            parser.error('n=%d no esta en la rejilla del escenario %d: %s'
                         % (args.n, _scenario, _n_list))
        _n_list = [args.n]
    if args.p is not None:
        if args.p not in _p_list:
            parser.error('p=%d no esta en la rejilla del escenario %d: %s'
                         % (args.p, _scenario, _p_list))
        _p_list = [args.p]

    _grida = None  # None -> k_grid() lo deriva como fracciones del fold correspondiente
    _gridv = None

    _z_lo, _z_hi = Z_RANGE.get(_scenario, Z_RANGE_DEFAULT)
    z = np.linspace(_z_lo, _z_hi, Z_POINTS)
    logging.info("z grid: [%g, %g] with %d points%s", _z_lo, _z_hi, Z_POINTS,
                 "" if _scenario in Z_RANGE else "  (fallback, not tuned to this scenario)")

    # alpha goes in the name, as in sim_lasso.py: the file is resumable, and
    # without it a run at a different alpha would silently append its rows to
    # those of the previous one.
    # Sharding needs a single cell: resume_csv maps a row count to a position
    # in the grid, which only works when the file holds one cell's rows.
    _sharded = args.rep_start is not None or args.rep_end is not None
    if _sharded and (args.n is None or args.p is None):
        parser.error('--rep-start/--rep-end requieren -N y -P: un shard es de '
                     'una sola celda')
    _rep_lo = 0 if args.rep_start is None else args.rep_start
    _rep_hi = _n_sims if args.rep_end is None else args.rep_end
    if not 0 <= _rep_lo < _rep_hi <= _n_sims:
        parser.error('rango de replicas invalido: [%d, %d) con B=%d'
                     % (_rep_lo, _rep_hi, _n_sims))

    # The cell goes in the name when the grid was restricted. Two cells
    # writing to one file would interleave their rows, and resume_csv maps a
    # row count to a position in the grid: it would resume the wrong cell.
    _cell = ''
    if args.n is not None:
        _cell += '_n{}'.format(args.n)
    if args.p is not None:
        _cell += '_p{}'.format(args.p)
    if _sharded:
        _cell += '_r{}-{}'.format(_rep_lo, _rep_hi)
    _out_path = os.path.join(
        _output_dir, 'cdf_scenario_{}_{}{}.csv'.format(_scenario, _alpha, _cell))
    header = ['SCENARIO', 'SIM', 'N', 'P', 'MSE_ECDF1', 'MSE_ECDF2',
          'MSE_NCDF1', 'MSE_NCDF2',
          'MSE_GAMLSS', 'MSE_GAMLSS_LOG', 'MSE_GAMLSS_PB']
    # MSE_GAMLSS     : linear predictor, identity link  (knows nothing)
    # MSE_GAMLSS_LOG : linear predictor, log link       (knows m is exponential)
    # MSE_GAMLSS_PB  : pb() on the true support         (knows the support)
    # The fourth rung, pb() on all p covariates, is bounded analytically by
    # the interaction component of m and is not simulated.
    _mu_vars, _sg_vars = ORACLE_SUPPORT.get(_scenario, (None, None))
    if _mu_vars is None:
        logging.warning('scenario %d has no declared true support: the '
                        'MSE_GAMLSS_PB column will be nan', _scenario)
    # Resumable: a run killed by a SLURM timeout is continued from the rows
    # already on disk instead of truncating them. Each (n, p) combo writes
    # exactly _n_sims rows in order, so the row count maps to a position.
    #
    # Unlike sim_lasso.py, a resumed run here reproduces an uninterrupted one
    # row for row, because each replicate is seeded from its own coordinates
    # rather than drawn from one stream set up once at the start. That is also
    # what makes a cell shardable across machines. See replicate_seed.
    _mode, _combos_done, _i_done, _n_done = resume_csv(_out_path, header, _n_sims)

    with open(_out_path, _mode, newline='') as file:
        writer = csv.writer(file)
        if _n_done == 0:
            logging.info(header)
            writer.writerow(header)
        else:
            logging.info("Resuming {}: {} rows already done".format(_out_path, _n_done))

        _combo_idx = 0
        for _n in _n_list:
            for _p in _p_list:
                if _combo_idx < _combos_done:
                    _combo_idx += 1
                    continue
                _i_start = (_rep_lo + _i_done if _combo_idx == _combos_done
                            else _rep_lo)
                _combo_idx += 1

                for _i in range(_i_start, _rep_hi):
                    # Seeded here, per replicate, and not once per process.
                    # This is what lets a cell be split across machines and a
                    # killed task be resumed, both without changing a single
                    # number: see replicate_seed. It also removes the old
                    # caveat that a resumed run's later rows came from a
                    # different point of the stream than an uninterrupted
                    # run's would have.
                    _seed = replicate_seed(_scenario, _n, _p, _i)
                    random.seed(_seed)
                    np.random.seed(_seed)

                    # ---- Training data + models (one fit per replicate) ----
                    _x, _y = simulate(_n, _p, _scenario)
                    knna1, fa1, ka1, pva1, knnv1, fv1, kv1, pvv1 = initialize_knn(
                        _x, _y, _grida, _gridv, quantile=(1 - _alpha))
                    knna2, fa2, ka2, pva2, knnv2, fv2, kv2, pvv2 = no_initialize_knn(
                        _x, _y, _grida, _gridv, quantile=(1 - _alpha))

                    # GAMLSS trained ONCE on the training data (does not depend on the test point)
                    r_df = r_package.gamlss_data(_x, _y)
                    with localconverter(pandas2ri.converter):
                        pandas_df = pd.DataFrame(pandas2ri.rpy2py(r_df))
                    r_fits = {
                        "lin": fit_or_none(r_package.gamlss_train, pandas_df),
                        "log": fit_or_none(r_package.gamlss_train_log, pandas_df),
                        "pb": None if _mu_vars is None else fit_or_none(
                            r_package.gamlss_train_pb, pandas_df,
                            StrVector(_mu_vars), StrVector(_sg_vars)),
                    }

                    # ---- Independent test set (fresh per replicate) ----
                    _x_test, _ = simulate(_n_test, _p, _scenario)   # only X is needed

                    # The five CDFs are evaluated for a whole block of test
                    # points per call instead of one point at a time. The k-NN
                    # methods already accepted an (n_samples, n_features)
                    # query; the one-row calls simply threw that away. On the R
                    # side the gain is far larger, because each old call also
                    # shipped the full training frame across rpy2 and rebuilt
                    # the model frame: 93x to 131x per call, measured, growing
                    # with n.
                    # The gamlss CDFs are NOT blocked. predictAll on a pb()
                    # model refits the smoothers against the new data, so its
                    # cost is per call and not per row: measured at n=5000,
                    # ten blocks of 500 take 89 s where one call of 5000 takes
                    # 12 s. Each matrix is (n_test, len(z)) float64, 40 MB at
                    # the paper's sizes, so holding all three is affordable
                    # while the k-NN side stays blocked, where the (block, k)
                    # neighbour matrix is what actually threatens memory.
                    r_cdf = {}
                    for _tag, _fitted in r_fits.items():
                        if _fitted is None:
                            continue
                        r_cdf[_tag] = np.asarray(r_package.gamlss_cdf_matrix(
                            _x_test, _fitted, r_df, z))

                    e1 = e2 = n1 = n2 = 0.0       # sums of squared errors
                    g = {t: 0.0 for t in r_fits}  # one per gamlss rung
                    for _s in range(0, len(_x_test), TEST_BLOCK):
                        xb = _x_test[_s:_s + TEST_BLOCK]
                        true_cdf = true_cdf_block(xb, z, _scenario)

                        pecdf1 = knna1.predict_ecdf(xb, z, k=ka1, quantile_value=0.1)
                        pecdf2 = knna2.predict_ecdf(xb, z, k=ka2, quantile_value=0.1)
                        ncdf1 = fitted_normal_cdf(knna1.predict(xb, ka1),
                                                  knnv1.predict(xb, kv1), z)
                        ncdf2 = fitted_normal_cdf(knna2.predict(xb, ka2),
                                                  knnv2.predict(xb, kv2), z)

                        e1 += float(np.sum((pecdf1 - true_cdf) ** 2))
                        e2 += float(np.sum((pecdf2 - true_cdf) ** 2))
                        n1 += float(np.sum((ncdf1 - true_cdf) ** 2))
                        n2 += float(np.sum((ncdf2 - true_cdf) ** 2))
                        for _tag, _m in r_cdf.items():
                            g[_tag] += float(np.sum(
                                (_m[_s:_s + TEST_BLOCK] - true_cdf) ** 2))

                    # The previous code averaged over z for each point and then
                    # over points. Every point contributes the same number of z
                    # values, so that equals one mean over all (point, z) pairs.
                    _den = float(len(_x_test) * len(z))
                    mse_ecdf1, mse_ecdf2 = e1 / _den, e2 / _den
                    mse_ncdf1, mse_ncdf2 = n1 / _den, n2 / _den
                    mse_g = {t: (g[t] / _den if r_fits[t] is not None
                                 else float("nan")) for t in r_fits}

                    logging.info(
                        "{:.0f},{:.0f},{:.0f},{:.0f},{:.6f},{:.6f},{:.6f},{:.6f},"
                        "{:.6f},{:.6f},{:.6f}".format(
                            _scenario, _i, _n, _p, mse_ecdf1, mse_ecdf2,
                            mse_ncdf1, mse_ncdf2,
                            mse_g["lin"], mse_g["log"], mse_g["pb"]))

                    writer.writerow([_scenario, _i, _n, _p,
                                     f"{mse_ecdf1:.6f}", f"{mse_ecdf2:.6f}",
                                     f"{mse_ncdf1:.6f}", f"{mse_ncdf2:.6f}",
                                     f'{mse_g["lin"]:.6f}', f'{mse_g["log"]:.6f}',
                                     f'{mse_g["pb"]:.6f}'])
                    file.flush()