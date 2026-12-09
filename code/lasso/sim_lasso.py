"""
Variable selection comparison study for heteroscedastic regression.

This module compares the performance of two variable selection methods in
heteroscedastic regression settings:

1. K-NN based variable selection with LASSO initialization (K-NN method)
2. Standard LASSO regression (LASSO method)

For each method, the study evaluates variable selection accuracy and false positive
rate (FPR) for both:
- Variables relevant to the mean function (f0)
- Variables relevant to the variance function (g0)

The simulation generates synthetic data under various scenarios with different
mean and variance structures, trains both methods, and compares their ability
to identify the true relevant variables.

Usage:
    python sim_lasso.py -s 11 -a 0.03

    Arguments:
        -s, --scenario: Simulation scenario number (1-12), default=11
        -a, --alpha: Significance level for variable selection, default=0.03

Output:
    - CSV file: lasso_scenario_{scenario}_{alpha}.csv with accuracy and FPR metrics

Author: Juan
Date: 2025
"""

import math
import argparse
import os
import sys

import logging
import csv

import random
import numpy as np
from sklearn import linear_model
from sklearn.linear_model import LassoCV

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from knnvs import initialize_knn
from sim_utils import resume_csv

# import matplotlib.pyplot as plt

logging.basicConfig(format='%(message)s', level=logging.INFO)
# logging.basicConfig(format='%(asctime)s %(levelname)s %(filename)s:%(lineno)d %(message)s', level=logging.INFO)
# logging.basicConfig(filename='example.log', encoding='utf-8', level=logging.DEBUG)
# logging.getLogger("matplotlib").setLevel(logging.WARNING)


def sim_scenario(x, scenario):
    """
    Define mean and variance functions for different simulation scenarios.

    This function implements 12 different data-generating processes with varying
    mean and variance structures. Each scenario models heteroscedastic regression
    with Y ~ N(f0(X), g0(X)), where f0 is the mean function and g0 is the variance
    function. This is the vectorized version that operates on matrices.

    Args:
        x (np.ndarray): Covariate matrix of shape (n, p).
        scenario (int): Scenario number (1-12).

    Returns:
        tuple: (f0, g0) where:
            - f0 (np.ndarray): Mean values E[Y|X] of shape (n,)
            - g0 (np.ndarray): Variance values Var[Y|X] of shape (n,)

    Scenarios:
        1:  Mean depends on x[1:3], constant variance (homoscedastic)
        2:  Constant mean, variance depends on x[0] (pure heteroscedastic)
        3:  Mean depends on x[1:3], variance depends on x[0]
        4:  Mean depends on x[0:3], constant variance
        5:  Constant mean, variance depends on x[0:3]
        6:  Mean depends on x[0:2], variance depends on x[2:4]
        7:  Mean depends on x[0:3], variance depends on x[1:4] (overlapping)
        8:  Mean depends on x[0:8], constant variance (high-dimensional)
        9:  Constant mean, variance depends on x[0:8] (high-dimensional)
        10: Mean depends on x[0:5], variance depends on x[6:8]
        11: Mean depends on x[0:4], variance depends on x[5:10]
        12: Mean = exp(3·x[0]·x[1]) (nonlinear), variance depends on x[2:4]

    Examples:
        >>> x = np.random.uniform(0, 1, (100, 10))
        >>> f0, g0 = sim_scenario(x, scenario=1)
        >>> print(f"Mean shape: {f0.shape}, Variance shape: {g0.shape}")
        Mean shape: (100,), Variance shape: (100,)
    """
    if scenario == 1:
        f0 = np.apply_along_axis(lambda z: 5 * np.sum(z[1:3]), 1, x)
        g0 = np.apply_along_axis(lambda z: 1, 1, x)
    elif scenario == 2:
        f0 = np.apply_along_axis(lambda z: 0, 1, x)
        g0 = np.apply_along_axis(lambda z: 5 * z[0], 1, x)
    elif scenario == 3:
        f0 = np.apply_along_axis(lambda z: 5 * np.sum(z[1:3]), 1, x)
        g0 = np.apply_along_axis(lambda z: 5 * z[0], 1, x)
    elif scenario == 4:
        f0 = np.apply_along_axis(lambda z: 5 * np.sum(z[0:3]), 1, x)
        g0 = np.apply_along_axis(lambda z: 1, 1, x)
    elif scenario == 5:
        f0 = np.apply_along_axis(lambda z: 0, 1, x)
        g0 = np.apply_along_axis(lambda z: 5 * np.sum(z[0:3]), 1, x)
    elif scenario == 6:
        f0 = np.apply_along_axis(lambda z: 5 * np.sum(z[0:2]), 1, x)
        g0 = np.apply_along_axis(lambda z: 5 * np.sum(z[3:5]), 1, x)
    elif scenario == 7:
        f0 = np.apply_along_axis(lambda z: 5 * np.sum(z[0:3]), 1, x)
        g0 = np.apply_along_axis(lambda z: 5 * np.sum(z[1:4]), 1, x)
    elif scenario == 8:
        f0 = np.apply_along_axis(lambda z: 5 * np.sum(z[0:7]), 1, x)
        g0 = np.apply_along_axis(lambda z: 1, 1, x)
    elif scenario == 9:
        f0 = np.apply_along_axis(lambda z: 0, 1, x)
        g0 = np.apply_along_axis(lambda z: 5 * np.sum(z[0:7]), 1, x)
    elif scenario == 10:
        f0 = np.apply_along_axis(lambda z: 5 * np.sum(z[0:5]), 1, x)
        g0 = np.apply_along_axis(lambda z: 5 * np.sum(z[7:9]), 1, x)
    elif scenario == 11:
        f0 = np.apply_along_axis(lambda z: 5 * np.sum(z[0:3]), 1, x)
        g0 = np.apply_along_axis(lambda z: 5 * np.sum(z[5:9]), 1, x)
    elif scenario == 12:
        f0 = np.apply_along_axis(lambda z: np.exp(3 * z[0] * z[1]), 1, x)
        g0 = np.apply_along_axis(lambda z: z[2] + z[3], 1, x)
    else:
        f0 = np.zeros(x.shape[0])
        g0 = np.zeros(x.shape[0])
    return f0, g0


def sim_config(scenario):
    """
    Configure sample sizes and dimensions for a given scenario.

    Returns appropriate combinations of sample sizes (n) and number of covariates (p)
    to simulate for each scenario. Different scenarios use different dimensionality
    settings based on their complexity.

    Args:
        scenario (int): Scenario number (1-12).

    Returns:
        tuple: (n0, p0) where:
            - n0 (list): Sample sizes to simulate [5000, 10000, 20000, 50000, 100000]
            - p0 (list): Number of covariates to simulate
                - [5, 10, 20, 25] for scenarios 4-7 (moderate dimensions)
                - [10, 25, 50, 100] for scenarios 8-12 (higher dimensions)
                - [3, 10, 20, 25] for other scenarios (lower dimensions)

    Examples:
        >>> n_list, p_list = sim_config(scenario=1)
        >>> print(f"Sample sizes: {n_list}")
        Sample sizes: [5000, 10000, 20000, 50000, 100000]
    """
    n0, p0 = [5000, 10000, 20000, 50000, 100000], [3, 10, 20, 25]
    # n0, p0 = [20000], [3, 10, 20, 25]  # Alternative for quick testing
    if 4 <= scenario < 8:
        p0 = [5, 10, 20, 50]
    elif 8 <= scenario < 13:
        p0 = [10, 25, 50, 100]
    return n0, p0


def sim_data(n, d, scenario):
    """
    Generate synthetic data for a given scenario.

    Simulates data from a heteroscedastic regression model:
        Y_i = f0(X_i) + sqrt(g0(X_i)) * epsilon_i

    where X_i ~ Uniform(0,1)^d and epsilon_i ~ N(0,1) are independent.
    The functions f0 and g0 are defined by the scenario.

    Args:
        n (int): Sample size (number of observations).
        d (int): Number of covariates/features.
        scenario (int): Scenario number (1-11) determining f0 and g0.

    Returns:
        tuple: (x, y) where:
            - x (np.ndarray): Covariate matrix of shape (n, d), dtype float32
            - y (np.ndarray): Response vector of shape (n,), dtype float64

    Examples:
        >>> np.random.seed(42)
        >>> x, y = sim_data(n=100, d=5, scenario=1)
        >>> print(f"X shape: {x.shape}, Y shape: {y.shape}")
        X shape: (100, 5), Y shape: (100,)
    """
    x = np.random.uniform(0, 1, (n, d)).astype('float32')
    eps = np.random.standard_normal(n)
    f0, g0 = sim_scenario(x, scenario)
    y = f0 + np.sqrt(g0) * eps
    return x, y


def sim_gt(scenario):
    """
    Return ground truth variable indices for a given scenario.

    Identifies which variables are truly relevant for the mean function (f0)
    and which are relevant for the variance function (g0) in each scenario.
    These ground truth sets are used to evaluate variable selection performance.

    Args:
        scenario (int): Scenario number (1-12).

    Returns:
        tuple: (f0, g0) where:
            - f0 (set): Set of variable indices relevant to the mean function
            - g0 (set): Set of variable indices relevant to the variance function

    Scenarios:
        1:  f0={1,2},           g0={}           - Only mean variables
        2:  f0={},              g0={0}          - Only variance variable
        3:  f0={1,2},           g0={0}          - Both mean and variance variables
        4:  f0={0,1,2},         g0={}           - Only mean variables (3 vars)
        5:  f0={},              g0={0,1,2}      - Only variance variables (3 vars)
        6:  f0={0,1},           g0={3,4}        - Disjoint sets
        7:  f0={0,1,2},         g0={1,2,3}      - Overlapping sets
        8:  f0={0,...,6},       g0={}           - High-dim mean only
        9:  f0={},              g0={0,...,6}    - High-dim variance only
        10: f0={0,1,2,3,4},     g0={7,8}        - High-dim disjoint
        11: f0={0,1,2},         g0={5,6,7,8}    - High-dim disjoint
        12: f0={0,1},           g0={2,3}        - Nonlinear mean (exp), disjoint variance

    Examples:
        >>> f_vars, g_vars = sim_gt(scenario=3)
        >>> print(f"Mean variables: {f_vars}")
        Mean variables: {1, 2}
        >>> print(f"Variance variables: {g_vars}")
        Variance variables: {0}
    """
    if scenario == 1:
        f0 = {1, 2}
        g0 = set()
    elif scenario == 2:
        f0 = set()
        g0 = {0}
    elif scenario == 3:
        f0 = {1, 2}
        g0 = {0}
    elif scenario == 4:
        f0 = {0, 1, 2}
        g0 = set()
    elif scenario == 5:
        f0 = set()
        g0 = {0, 1, 2}
    elif scenario == 6:
        f0 = {0, 1}
        g0 = {3, 4}
    elif scenario == 7:
        f0 = {0, 1, 2}
        g0 = {1, 2, 3}
    elif scenario == 8:
        f0 = {0, 1, 2, 3, 4, 5, 6}
        g0 = set()
    elif scenario == 9:
        f0 = set()
        g0 = {0, 1, 2, 3, 4, 5, 6}
    elif scenario == 10:
        f0 = {0, 1, 2, 3, 4}
        g0 = {7, 8}
    elif scenario == 11:
        f0 = {0, 1, 2}
        g0 = {5, 6, 7, 8}
    elif scenario == 12:
        f0 = {0, 1}
        g0 = {2, 3}
    else:
        f0 = set()
        g0 = set()
    return f0, g0


def tested_selection(pvalues, alpha, p_total):
    """The variables the selection test itself rejects, with no fallback.

    `select_features` in knnvs replaces an empty selection with *all* the
    features, so that the downstream k-NN always has something to fit on. That
    is the right thing for the estimator and the wrong thing for measuring the
    test: in a scenario whose true support is empty, the correct outcome is to
    reject nothing, and the fallback turns that success into a selection of
    every variable -- accuracy 0 and FPR 1 instead of accuracy 1 and FPR 0.

    The p-values that `initialize_knn` returns are the raw output of the
    t-tests, untouched by the fallback, so the decision the test actually made
    is recoverable from them. The rule reproduced here is the one in
    `select_features`: reject feature j iff p_j < alpha / p_total (Bonferroni).

    Using this for the reported accuracy changes no estimate: the k-NN models
    are still fitted on the selection that `select_features` returned.
    """
    return set(np.flatnonzero(np.asarray(pvalues) < alpha / p_total).tolist())


def assess(ground_truth, selected_vars):
    """
    Evaluate variable selection performance.

    Computes accuracy (recall/sensitivity) and false positive rate (FPR) for
    variable selection methods. Handles edge cases where ground truth or
    selected sets are empty.

    Args:
        ground_truth (set or array-like): Set of indices of true relevant variables.
        selected_vars (set or array-like): Set of indices of variables selected by the method.

    Returns:
        tuple: (accuracy, fpr) where:
            - accuracy (float): Proportion of true variables that were selected
                               = |selected ∩ truth| / |truth|
                               Returns 1 if both sets are empty, 0 if truth is empty but selected is not
            - fpr (float): Proportion of selected variables that are false positives
                          = |selected - truth| / |selected|
                          Returns 0 if no variables were selected

    Examples:
        >>> ground_truth = {0, 1, 2}
        >>> selected_vars = {0, 1, 3, 4}
        >>> acc, fpr = assess(ground_truth, selected_vars)
        >>> print(f"Accuracy: {acc:.2f}, FPR: {fpr:.2f}")
        Accuracy: 0.67, FPR: 0.50

        >>> # Edge case: both empty
        >>> acc, fpr = assess(set(), set())
        >>> print(f"Accuracy: {acc:.2f}, FPR: {fpr:.2f}")
        Accuracy: 1.00, FPR: 0.00
    """
    # Ensure ground_truth is a set
    # if not isinstance(ground_truth, set):
    #     ground_truth = set(ground_truth)

    # # Ensure selected_vars is a set
    # if not isinstance(selected_vars, set):
    #     selected_vars = set(selected_vars)

    # # Calculate Accuracy (recall/sensitivity)
    # if len(ground_truth) == 0 and len(selected_vars) == 0:
    #     accuracy = 1  # Perfect if both are empty
    # else:
    #     accuracy = 0 if len(ground_truth) == 0 else len(selected_vars.intersection(ground_truth)) / len(ground_truth)

    # # Calculate False Positive Rate (FPR)
    # fpr = 0 if len(selected_vars) == 0 else len(selected_vars - ground_truth) / len(selected_vars)

    # return accuracy, fpr
    if len(ground_truth) == 0:
        acc = 1.0 if len(selected_vars) == 0 else 0.0
        fpr = 0.0 if len(selected_vars) == 0 else 1.0
        return acc, fpr
    accuracy = len(selected_vars & ground_truth) / len(ground_truth)
    fpr = len(selected_vars - ground_truth) / len(selected_vars) if selected_vars else 0.0
    return accuracy, fpr


if __name__ == '__main__':
    """
    Main execution block for variable selection comparison study.

    This simulation study:
    1. Generates synthetic data according to the specified scenario
    2. Performs variable selection using:
       - K-NN method with LASSO initialization (for mean and variance)
       - Standard LASSO regression (only for mean)
    3. Evaluates selection accuracy and FPR against ground truth
    4. Saves results to CSV file

    The simulation loops over:
    - Different sample sizes (n)
    - Different dimensionalities (p)
    - Monte Carlo repetitions (300)

    Metrics reported:
    - ACC_FA_KNN: Accuracy of K-NN method for mean variables
    - FPR_FA_KNN: False positive rate of K-NN method for mean variables
    - ACC_FA_LAS: Accuracy of LASSO method for mean variables
    - FPR_FA_LAS: False positive rate of LASSO method for mean variables
    - ACC_FV_KNN: Accuracy of K-NN method for variance variables
    - FPR_FV_KNN: False positive rate of K-NN method for variance variables
    - ACC_FV_LAS: Accuracy of LASSO method for variance variables (using mean selection)
    - FPR_FV_LAS: False positive rate of LASSO method for variance variables
    """
    parser = argparse.ArgumentParser(
        description='Variable Selection Comparison Study for Heteroscedastic Regression')
    parser.add_argument('-s', '--scenario', default="11", type=int,
                       help='Simulation scenario number (1-12)')
    parser.add_argument('-a', '--alpha', default="0.03", type=float,
                       help='Significance level for variable selection (default: 0.03)')
    parser.add_argument('-o', '--output-dir', default=".", type=str,
                       help='Directory where CSV results will be saved (default: current directory)')
    args = parser.parse_args()

    _scenario = args.scenario
    _alpha = args.alpha
    _output_dir = args.output_dir
    os.makedirs(_output_dir, exist_ok=True)

    # Set random seeds for reproducibility
    random.seed(1)
    np.random.seed(1)

    # Simulation configuration
    _n_sims = 300  # Number of Monte Carlo repetitions
    _n_list, _p_list = sim_config(_scenario)  # Get n and p values to simulate

    _str_sim = 'lasso_scenario_{}_{}'.format(_scenario, _alpha)  # Identifier string

    # Grid search values for optimal k selection in mean and variance estimation
    _grida = None  # None -> k_grid() lo deriva como fracciones del fold correspondiente
    _gridv = None

    # Get ground truth variable sets for this scenario
    ga, gv = sim_gt(_scenario)  # ga: mean vars, gv: variance vars

    # Open CSV file to save results (resumable: skips combos/sims already
    # written by a previous run that got interrupted, e.g. a SLURM timeout)
    _out_path = os.path.join(_output_dir, 'lasso_scenario_{}_{}.csv'.format(_scenario, _alpha))
    # The raw t-test p-values and the selected k are stored alongside the
    # summary metrics, in the same format the main simulation scripts use, so
    # that make_selection_table.py can read them.
    #
    # The reason is that assess() fixes one definition of each metric --
    # accuracy is recall, |sel & truth| / |truth|, and "FPR" is actually the
    # false discovery proportion, |sel - truth| / |sel|, which degenerates to a
    # 0/1 indicator when the true support is empty. Those are defensible
    # choices but they are not the only ones, and without the p-values a
    # different definition cannot be computed without repeating the whole run.
    # Storing them costs a few MB and makes every selection metric
    # recoverable offline. SEL_LAS does the same for the Lasso: without it only
    # the k-NN metrics could be recomputed under a new definition, and the
    # table would end up comparing two columns measured differently.
    #
    # Note the p-value arrays are written as numpy reprs and contain embedded
    # newlines, exactly as in sim/*/data/*.csv. Count rows with the csv module,
    # never with wc -l.
    _header = ['SCENARIO', 'N_SIMS', 'ALPHA', 'N', 'P', 'ACC_FA_KNN', 'FPR_FA_KNN', 'ACC_FA_LAS', 'FPR_FA_LAS',
               'ACC_FV_KNN', 'FPR_FV_KNN', 'ACC_FV_LAS', 'FPR_FV_LAS',
               'PVA', 'PVV', 'KA', 'KV', 'SEL_LAS']
    _mode, _combos_done, _i_done, _n_done = resume_csv(_out_path, _header, _n_sims)

    with open(_out_path, _mode, newline='') as file:
        writer = csv.writer(file)
        if _n_done == 0:
            logging.info(_header)
            writer.writerow(_header)
        else:
            logging.info("Resuming {}: {} rows already done".format(_out_path, _n_done))

        _combo_idx = 0
        # Loop over sample sizes
        for _n in _n_list:
            # Loop over dimensions
            for _p in _p_list:
                if _combo_idx < _combos_done:
                    _combo_idx += 1
                    continue
                _i_start = _i_done if _combo_idx == _combos_done else 0
                _combo_idx += 1
                # Monte Carlo repetitions
                for _i in range(_i_start, _n_sims):
                    # Generate synthetic dataset
                    _x, _y = sim_data(_n, _p, _scenario)

                    # METHOD 1: K-NN based variable selection
                    # Returns selected variables for mean (fa_knn) and variance (fv_knn)
                    knna, fa_knn, ka, pva, knnv, fv_knn, kv, pvv = initialize_knn(
                        _x, _y, _grida, _gridv, quantile=(1 - _alpha))
                    # knna: K-NN regressor for mean
                    # fa_knn: selected variables for mean
                    # knnv: K-NN regressor for variance
                    # fv_knn: selected variables for variance

                    # METHOD 2: Standard LASSO regression
                    # Sparsity parameter lambda selected by 5-fold cross-validation
                    # (consistent with the "selected via cross-validation" statement in the paper).
                    # float64, not the float32 that sim_data returns for FAISS.
                    # LassoCV precomputes the Gram matrix and then validates one
                    # element of it against a recomputation. With fit_intercept
                    # the columns are centred, so that element is a dot product
                    # of two zero-mean vectors: small relative to the terms being
                    # summed, which makes the float32 rounding error blow up in
                    # relative terms (3.7e-7 to 6e-5 measured on this design).
                    # scikit-learn 1.0.2 checks it with a fixed rtol=1e-7 and
                    # raises; later versions relax rtol to 1e-4 for float32, so
                    # the failure depends on the installed version. In float64
                    # the same error is 1e-16 to 5e-14 and the check passes
                    # everywhere. The Lasso solution is unchanged; only the
                    # arithmetic precision of the fit differs.
                    clf = LassoCV(cv=5, n_jobs=-1, max_iter=5000, random_state=1)
                    clf.fit(_x.astype(np.float64), _y.astype(np.float64))
                    # Non-zero coefficients (with numerical tolerance); includes negative ones.
                    indices = np.where(np.abs(clf.coef_) > 1e-8)
                    fa_las = indices[0]  # Selected variables for mean

                    # The k-NN selection is scored on what the test decided,
                    # not on what select_features handed to the estimator; see
                    # tested_selection() for why the two differ.
                    sel_a = tested_selection(pva, _alpha, _p)
                    sel_v = tested_selection(pvv, _alpha, _p)

                    # EVALUATION: Calculate Accuracy and FPR for mean variables
                    acc_fa_knn, fpr_fa_knn = assess(ga, sel_a)  # K-NN method
                    acc_fa_las, fpr_fa_las = assess(ga, set(fa_las))  # LASSO method

                    # EVALUATION: Calculate Accuracy and FPR for variance variables
                    acc_fv_knn, fpr_fv_knn = assess(gv, sel_v)  # K-NN method
                    acc_fv_las, fpr_fv_las = assess(gv, set(fa_las))  # LASSO (using mean selection)

                    # Debug output showing ground truth vs selected variables
                    print('GA {} - FA KNN {} - FA LAS {}'.format(ga, sorted(sel_a), fa_las))
                    print('GV {} - FV KNN {} - FV LAS {}'.format(gv, sorted(sel_v), fa_las))

                    # Log results to console
                    logging.info("{:.0f},{:.0f},{:.2f},{:.0f},{:.0f},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f},"
                                 "{:.2f}".format(_scenario, _i, _alpha, _n, _p, acc_fa_knn, fpr_fa_knn,
                                                 acc_fa_las, fpr_fa_las, acc_fv_knn, fpr_fv_knn, acc_fv_las,
                                                 fpr_fv_las))

                    # Write results to CSV
                    writer.writerow([_scenario, _i, f"{_alpha:.2f}",  f"{_n:.2f}", f"{_p:.2f}",
                                     f"{acc_fa_knn:.2f}", f"{fpr_fa_knn:.2f}",
                                     f"{acc_fa_las:.2f}", f"{fpr_fa_las:.2f}",
                                     f"{acc_fv_knn:.2f}", f"{fpr_fv_knn:.2f}",
                                     f"{acc_fv_las:.2f}", f"{fpr_fv_las:.2f}",
                                     pva, pvv, ka, kv,
                                     " ".join(str(int(j)) for j in fa_las)])

                    file.flush()  # Ensure data is written to disk after each iteration