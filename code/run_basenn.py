"""Compare base learners inside the VS-k-NN pipeline.

Reviewer 2 asked for a numerical comparison against weighted k-NN (Mack, 1980)
and the two-scale distributional nearest-neighbour estimator (Demirkaya et
al., JASA 2024).  A head-to-head on the conditional mean would not answer the
question that matters here: WNN and TDNN estimate a mean, while this paper's
object is the pair (m, sigma^2) together with the selection test, so such a
comparison would drop everything the method contributes.

What this script runs instead is the same four-fold pipeline of
``knnvs.initialize_knn`` with the base learner swapped, three arms sharing one
selection step, one fold layout and one candidate grid:

    k-NN   plain average            (the published method)
    WNN    kernel-weighted average  (Mack, 1980)
    TDNN   two-scale distributional (Demirkaya et al., 2024)

So the question it answers is whether the contribution is the base learner or
the selection-plus-joint-estimation scheme around it, and whether that scheme
improves when a better base learner is dropped into it.

Because the variance is fitted on the squared residuals of the mean fit, a
change of base learner propagates: a better mean gives cleaner residuals and
therefore a different variance fit.  Both components use the same arm.

Usage
-----
    python run_basenn.py --scenario 3 --n 5000 --p 10 --reps 5
    python run_basenn.py --list
    python run_basenn.py --scenario 12 --reps 100 --out basenn_12.csv

Each row written is one replicate of one (arm, n, p) cell.
"""

import argparse
import csv
import hashlib
import logging
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from basenn import TdnnBag, WnnBag, select_best_k_generic  # noqa: E402
from knnvs import KnnBag, k_grid, select_features  # noqa: E402
from knnvs import fold_sizes, select_best_k, select_best_k_v  # noqa: E402

logging.basicConfig(format="%(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

# Nominal level of the selection test, as in the published runs.
ALPHA = 0.01
# Nominal coverage of the prediction intervals.
COVERAGE = 0.95
# Points drawn to evaluate the integrated errors.
N_TEST = 5000

ARMS = ("knn", "wnn", "tdnn")


# --------------------------------------------------------------------------
# Scenarios.  Only those used by the comparison are defined, with the mean and
# variance of Table 1 and the same p grid as the published runs.
# --------------------------------------------------------------------------
SCENARIOS = {
    3: {
        "desc": "small-p: m = 5*(x2+x3), v = 5*x1",
        "mean": lambda z: 5.0 * (z[:, 1] + z[:, 2]),
        "var": lambda z: 5.0 * z[:, 0],
        "sm": [1, 2],
        "sv": [0],
        "p": [3, 10, 20, 25],
    },
    6: {
        "desc": "moderate-p: m = 5*(x1+x2), v = 5*(x4+x5)",
        "mean": lambda z: 5.0 * (z[:, 0] + z[:, 1]),
        "var": lambda z: 5.0 * (z[:, 3] + z[:, 4]),
        "sm": [0, 1],
        "sv": [3, 4],
        "p": [5, 10, 20, 50],
    },
    10: {
        "desc": "large-p: m = 5*sum(x1..x5), v = 5*(x8+x9)",
        "mean": lambda z: 5.0 * z[:, 0:5].sum(axis=1),
        "var": lambda z: 5.0 * (z[:, 7] + z[:, 8]),
        "sm": [0, 1, 2, 3, 4],
        "sv": [7, 8],
        "p": [10, 25, 50, 100],
    },
    12: {
        "desc": "conditional-distribution design: m = exp(3*x1*x2), v = x3+x4",
        "mean": lambda z: np.exp(3.0 * z[:, 0] * z[:, 1]),
        "var": lambda z: z[:, 2] + z[:, 3],
        "sm": [0, 1],
        "sv": [2, 3],
        "p": [10, 25, 50, 100],
    },
}

N_LIST = [5000, 10000, 20000, 50000, 100000]


def replicate_seed(scenario, n, p, rep, arm):
    """Seed derived by hashing, so adjacent replicates are not correlated.

    The arm is deliberately *excluded* from the key: the three arms of a
    replicate then see byte-identical data, which turns the comparison into a
    paired one and removes the sampling variation between them.
    """
    key = "basenn-%d-%d-%d-%d" % (scenario, n, p, rep)
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")


def simulate(cfg, n, p, rng):
    """Draw (x, y) from the location-scale model with uniform covariates."""
    x = rng.uniform(0, 1, (n, p)).astype("float32")
    sigma2 = cfg["var"](x)
    if np.any(sigma2 < 0):
        raise ValueError("negative conditional variance in the design")
    y = cfg["mean"](x) + np.sqrt(sigma2) * rng.standard_normal(n)
    return x, y.astype("float32")


def make_bag(arm, x, y, rows, cols):
    """Build the base learner of the requested arm."""
    if arm == "knn":
        return KnnBag(x, y, rows, cols)
    if arm == "wnn":
        return WnnBag(x, y, rows, cols)
    if arm == "tdnn":
        return TdnnBag(x, y, rows, cols)
    raise ValueError("unknown arm %r; expected one of %s" % (arm, ", ".join(ARMS)))


def tune(arm, bag, x, y, grid, variance=False):
    """Choose k for the given arm, by leave-one-out on the fitting fold."""
    if arm == "knn":
        return select_best_k_v(bag, x, y, grid=grid) if variance else select_best_k(
            bag, x, y, grid=grid
        )
    return select_best_k_generic(bag, x, y, grid=grid)


def tested_selection(pvalues, alpha, p_total):
    """The variables the test itself rejects, with no fallback.

    ``knnvs.select_features`` substitutes the whole feature set when nothing
    passes the Bonferroni threshold, so that the downstream estimator always
    has something to fit on.  That is right for the estimator and wrong for
    measuring the test: where the true support is empty the correct outcome
    is to reject nothing, and the fallback reports that success as a
    selection of every variable, turning recall 1 and FPR 0 into recall 0 and
    FPR 1.  This is the artefact Reviewer 1 observed in Scenario 9.

    The returned p-values are the raw test output, so the decision actually
    taken is recoverable.  The rule here is the one inside ``select_features``:
    reject j iff ``p_j < alpha / p_total``.  Estimation is unaffected — the
    models are still fitted on whatever ``select_features`` handed back.

    This mirrors ``tested_selection`` in ``lasso/sim_lasso.py``, which is how
    the published feature-selection tables are measured.
    """
    return np.flatnonzero(np.asarray(pvalues) < alpha / p_total)


def fit_pipeline(arm, x, y, seed, quantile):
    """The four-fold pipeline of Figure 2, with the base learner swapped.

    Returns the two fitted bags, the supports used for fitting, the chosen
    smoothing parameters and the raw t-test p-values of both components.  The
    fold split is driven by ``seed`` and is the same for every arm of a
    replicate.
    """
    rng = np.random.RandomState(seed)
    n = x.shape[0]
    cuts = np.cumsum(fold_sizes(n))[:-1]
    i1, i2, i3, i4 = np.split(rng.permutation(n), cuts)

    # D1 selects for the mean, D2 fits it.
    features_avg, pv_avg = select_features(x[i1], y[i1], grida=None, quantile=quantile)
    bag_a = make_bag(arm, x[i2], y[i2], np.arange(i2.size), features_avg)
    k_avg = tune(arm, bag_a, x[i2], y[i2], k_grid(i2.size))

    # D3 selects for the variance on squared residuals, D4 fits it.
    resid3 = np.square(y[i3] - bag_a.predict(x[i3], k_avg))
    features_var, pv_var = select_features(
        x[i3], resid3, grida=None, quantile=quantile
    )
    resid4 = np.square(y[i4] - bag_a.predict(x[i4], k_avg))
    bag_v = make_bag(arm, x[i4], resid4, np.arange(i4.size), features_var)
    k_var = tune(arm, bag_v, x[i4], resid4, k_grid(i4.size), variance=True)

    return (bag_a, features_avg, k_avg, pv_avg,
            bag_v, features_var, k_var, pv_var)


def recall(selected, truth):
    """Fraction of the true support recovered, 1.0 when the support is empty."""
    truth = set(truth)
    if not truth:
        return 1.0
    return len(truth & set(selected)) / len(truth)


def false_positive_rate(selected, truth, p):
    """Fraction of the inactive covariates wrongly selected."""
    truth = set(truth)
    inactive = p - len(truth)
    if inactive <= 0:
        return 0.0
    return len(set(selected) - truth) / inactive


def evaluate(cfg, bag_a, k_avg, bag_v, k_var, p, rng):
    """Integrated errors and interval coverage on a fresh test sample."""
    xt = rng.uniform(0, 1, (N_TEST, p)).astype("float32")
    m_true = cfg["mean"](xt)
    v_true = cfg["var"](xt)

    m_hat = bag_a.predict(xt, k_avg)
    v_hat = bag_v.predict(xt, k_var)

    mse_m = float(np.mean((m_true - m_hat) ** 2))
    mse_v = float(np.mean((v_true - v_hat) ** 2))

    # Prediction intervals of Section 3.6: Gaussian, scaled by the estimated
    # conditional standard deviation.  Coverage is measured against fresh
    # responses drawn at the same covariates.
    y_new = m_true + np.sqrt(np.maximum(v_true, 0.0)) * rng.standard_normal(N_TEST)
    z = 1.959963984540054  # two-sided 95%
    half = z * np.sqrt(np.maximum(v_hat, 0.0))
    covered = np.abs(y_new - m_hat) <= half
    cover = float(np.mean(covered))
    width = float(np.mean(2.0 * half))
    return mse_m, mse_v, cover, width


HEADER = [
    "ARM", "SCENARIO", "REP", "N", "P",
    "MSEA", "MSEV", "COVER", "WIDTH",
    "REC_A", "FPR_A", "REC_V", "FPR_V",
    "KA", "KV", "NSEL_A", "NSEL_V", "SECS",
]


def default_outfile(outdir, scenario, n, p, lo, hi):
    """One file per cell, so array tasks never write to the same place."""
    stem = "basenn_s%d" % scenario
    if n:
        stem += "_n%d" % n
    if p:
        stem += "_p%d" % p
    stem += "_r%d-%d" % (lo, hi)
    return os.path.join(outdir or ".", stem + ".csv")


def rows_already_done(path):
    """The ``(arm, scenario, n, p, rep)`` keys this file already holds.

    The scenario belongs in the key even though an array task writes one cell
    of one scenario per file: pooling several scenarios into a single ``--out``
    is allowed, and without it the second scenario's cells collide with the
    first's and are skipped in silence.

    Resuming on the key rather than on a row count is what makes a task that
    was killed mid-replicate safe to resubmit: the arms of one replicate are
    written as three separate rows, so a count would either redo work or skip
    an arm that never ran.  An unterminated final line is discarded, as it
    belongs to a row that was being written when the job died.
    """
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return set()
    done = set()
    with open(path, newline="") as fh:
        text = fh.read()
    if not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
    for row in csv.DictReader(text.splitlines()):
        try:
            done.add((row["ARM"], int(row["SCENARIO"]), int(row["N"]),
                      int(row["P"]), int(row["REP"])))
        except (KeyError, TypeError, ValueError):
            continue  # header repeated or a malformed line: ignore it
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-s", "--scenario", type=int, choices=sorted(SCENARIOS))
    ap.add_argument("-N", "--n", type=int, help="restrict to this sample size")
    ap.add_argument("-P", "--p", type=int, help="restrict to this dimension")
    ap.add_argument("-r", "--reps", type=int, default=100)
    ap.add_argument("--rep-start", type=int, default=0)
    ap.add_argument("--arms", default=",".join(ARMS),
                    help="comma-separated subset of: " + ", ".join(ARMS))
    ap.add_argument("-a", "--alpha", type=float, default=ALPHA)
    ap.add_argument("-o", "--out", default=None, help="CSV to append to")
    ap.add_argument("--outdir", default=None,
                    help="directory for the per-cell CSV when --out is absent")
    ap.add_argument("--list", action="store_true",
                    help="print the cells that would run and exit")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = [a for a in arms if a not in ARMS]
    if bad:
        ap.error("unknown arm(s) %s; expected from %s" % (bad, ", ".join(ARMS)))

    if args.list:
        for s in sorted(SCENARIOS):
            cfg = SCENARIOS[s]
            print("scenario %-3d %s" % (s, cfg["desc"]))
            print("    n: %s" % N_LIST)
            print("    p: %s" % cfg["p"])
        return 0

    if args.scenario is None:
        ap.error("--scenario is required unless --list is given")
    cfg = SCENARIOS[args.scenario]

    ns = [args.n] if args.n else list(N_LIST)
    ps = [args.p] if args.p else list(cfg["p"])
    if args.n and args.n not in N_LIST:
        ap.error("n=%d is not in the grid %s" % (args.n, N_LIST))
    if args.p and args.p not in cfg["p"]:
        ap.error("p=%d is not in the grid %s of scenario %d"
                 % (args.p, cfg["p"], args.scenario))

    out = args.out or default_outfile(args.outdir, args.scenario, args.n, args.p,
                                      args.rep_start, args.reps)
    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)
    done = rows_already_done(out)
    fresh = not os.path.exists(out) or os.path.getsize(out) == 0
    if done:
        logger.info("resuming %s: %d rows already present", out, len(done))
    quantile = 1.0 - args.alpha

    with open(out, "a", newline="") as fh:
        w = csv.writer(fh)
        if fresh:
            w.writerow(HEADER)
        for n in ns:
            for p in ps:
                for rep in range(args.rep_start, args.reps):
                    todo = [a for a in arms
                            if (a, args.scenario, n, p, rep) not in done]
                    if not todo:
                        continue
                    seed = replicate_seed(args.scenario, n, p, rep, None)
                    # Identical data for every arm: the comparison is paired.
                    data_rng = np.random.default_rng(seed)
                    x, y = simulate(cfg, n, p, data_rng)
                    for arm in todo:
                        t0 = time.time()
                        try:
                            bag_a, fa, ka, pva, bag_v, fv, kv, pvv = fit_pipeline(
                                arm, x, y, seed, quantile
                            )
                        except ValueError as exc:
                            logger.warning(
                                "skipped arm=%s n=%d p=%d rep=%d: %s",
                                arm, n, p, rep, exc,
                            )
                            continue
                        eval_rng = np.random.default_rng(seed + 1)
                        mse_m, mse_v, cover, width = evaluate(
                            cfg, bag_a, ka, bag_v, kv, p, eval_rng
                        )
                        # Selection is scored on the test's own decision, not
                        # on the fallback-padded set the estimators were fitted
                        # on; see tested_selection.
                        sa = tested_selection(pva, args.alpha, p)
                        sv = tested_selection(pvv, args.alpha, p)
                        row = [
                            arm, args.scenario, rep, n, p,
                            mse_m, mse_v, cover, width,
                            recall(sa, cfg["sm"]),
                            false_positive_rate(sa, cfg["sm"], p),
                            recall(sv, cfg["sv"]),
                            false_positive_rate(sv, cfg["sv"], p),
                            int(ka), int(kv), len(sa), len(sv),
                            round(time.time() - t0, 2),
                        ]
                        w.writerow(row)
                        fh.flush()
                        logger.info(
                            "%-5s s%-3d n=%-6d p=%-4d rep=%-4d "
                            "mseA=%.4f mseV=%.4f cover=%.3f  %.1fs",
                            arm, args.scenario, n, p, rep,
                            mse_m, mse_v, cover, row[-1],
                        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
