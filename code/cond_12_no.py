"""Scenario 12 without feature selection, the No-FS half of Table B9.

Scenario 12 is the entry of Table 1 whose mean is not additive,
m(X) = exp(3*X1*X2) and sigma^2(X) = X3 + X4, and until now it only fed the
conditional-distribution study of Section 5.2. Running it here answers a
question none of Scenarios 1-11 can: the selection test of Section 3 is
marginal, variable by variable, and in an additive mean every active variable
has marginal signal by construction. A product is the case where a marginal
screen could fail.

Note that sigma^2 carries no factor of 5, unlike every other scenario, while
the mean reaches e^3 ~ 20. That ratio is what makes the variance step hard
here: the residual carries (m - mhat)^2 on top of sigma^2, so an error in the
mean that would be negligible elsewhere can swamp the variance signal until n
is large. The results are expected to show exactly that, and it is a finding,
not a defect to be hidden.

The companion run with selection is cond_12.py. Both are resumable: if
SLURM kills the job on the time limit, submit the same script again and it
continues from the rows already in the CSV, which stays in the working
directory until the grid is complete.
"""

import csv
import logging
import math
import random

import numpy as np
import sklearn.metrics as skl

from knnvs import KnnVar, no_initialize_knn
from sim_utils import resume_csv

logging.basicConfig(format='%(message)s', level=logging.INFO)


def f0(z): return math.exp(3 * z[0] * z[1])      # m: exp(3*X1*X2)   Sm = {1,2}


def g0(z): return z[2] + z[3]                    # sigma^2: X3 + X4  Ssigma = {3,4}


def simulate(n, d):
    x = np.random.uniform(0, 1, (n, d)).astype('float32')
    eps = np.random.standard_normal(n)
    y = np.zeros(n).astype('float32')
    for j in range(n):
        y[j] = f0(x[j]) + math.sqrt(g0(x[j])) * eps[j]
    return x, y


if __name__ == '__main__':

    random.seed(1)
    np.random.seed(1)

    n_sims = 300
    n_list = [5000, 10000, 20000, 50000, 100000]
    p_list = [10, 25, 50, 100]

    str_sim = 'cond12-no-fs-[0:2]-[2:4]'
    fa_gt = np.array([0, 1])      # ground truth, mean
    fv_gt = np.array([2, 3])      # ground truth, variance

    grida = None   # None -> k_grid() derives it as fractions of the matching fold
    gridv = None

    OUTFILE = 'cond12_no.csv'
    HEADER = ['DESC', 'N_SIMS', 'ACC_FS_A', 'PVA', 'ACC_FS_V', 'PVV',
              'N', 'P', 'KA', 'KV', 'MSEA', 'MSEV']
    mode, combos_done, i_done, n_done = resume_csv(OUTFILE, HEADER, n_sims)

    with open(OUTFILE, mode, newline='') as file:
        writer = csv.writer(file)
        if n_done == 0:
            logging.info(",".join(HEADER))
            writer.writerow(HEADER)
        else:
            logging.info("Resuming {}: {} rows already done".format(OUTFILE, n_done))

        combo_idx = 0
        for n in n_list:
            for p in p_list:
                if combo_idx < combos_done:
                    combo_idx += 1
                    continue
                i_start = i_done if combo_idx == combos_done else 0
                combo_idx += 1
                for i in range(i_start, n_sims):
                    x, y = simulate(n, p)
                    knna, fa, ka, pva, knnv, fv, kv, pvv = no_initialize_knn(
                        x, y, grida, gridv, quantile=(1 - 0.01))
                    knn = KnnVar(knna, knnv)

                    acc_sel_m = len(set(fa) & set(fa_gt)) / max(fa.shape[0], fa_gt.shape[0])
                    acc_sel_v = len(set(fv) & set(fv_gt)) / max(fv.shape[0], fv_gt.shape[0])

                    xt = np.random.uniform(0, 1, (5000, p)).astype('float32')
                    ma = np.apply_along_axis(f0, 1, xt)
                    msea = skl.mean_squared_error(ma, knn.predict_average(xt, k=ka))
                    va = np.apply_along_axis(g0, 1, xt)
                    msev = skl.mean_squared_error(va, knn.predict_variance(xt, k=kv))

                    row = [str_sim, i, acc_sel_m, pva, acc_sel_v, pvv, n, p, ka, kv, msea, msev]
                    logging.info(",".join(str(c) for c in row))
                    writer.writerow(row)
                    file.flush()
