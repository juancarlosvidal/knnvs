"""Checks for the alternative base learners of :mod:`basenn`.

Run with ``python -m pytest code/test_basenn.py``, or directly with
``python code/test_basenn.py`` if pytest is not installed.

Three things are worth pinning down and are easy to get wrong:

* the DNN weights, which are asserted against a brute-force enumeration of
  every subset rather than against themselves;
* the two-scale combination, which must cancel the leading bias term exactly;
* the claim that swapping the base learner leaves the published method alone,
  checked by reproducing :func:`knnvs.initialize_knn` through the comparison
  harness.
"""

import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import knnvs  # noqa: E402
from basenn import (  # noqa: E402
    TdnnBag,
    WnnBag,
    dnn_weights,
    kernel_weights,
    scale_from_k,
    select_best_k_generic,
    tdnn_combination,
)
from knnvs import KnnBag  # noqa: E402


# --------------------------------------------------------------------------
# DNN weights
# --------------------------------------------------------------------------
def test_scale_one_is_the_global_mean():
    """s = 1 draws a single point, so every observation weighs 1/n."""
    for n in (5, 50, 500):
        w = dnn_weights(n, 1)
        assert w.size == n
        assert np.allclose(w, 1.0 / n, atol=1e-12)


def test_scale_n_is_the_nearest_neighbour():
    """s = n draws the whole sample, whose 1-NN is the overall nearest."""
    for n in (5, 50, 500):
        w = dnn_weights(n, n)
        assert w.size == 1
        assert abs(w[0] - 1.0) < 1e-12


def test_weights_match_brute_force_enumeration():
    """w_i against the exact frequency over all C(n, s) subsets."""
    for n, s in [(8, 3), (10, 4), (12, 5), (9, 2), (11, 7)]:
        counts = np.zeros(n)
        for subset in itertools.combinations(range(n), s):
            counts[min(subset)] += 1  # the 1-NN of the subset is its closest
        brute = counts / counts.sum()
        w = dnn_weights(n, s)
        padded = np.zeros(n)
        padded[: w.size] = w
        assert np.allclose(padded, brute, atol=1e-12), (n, s)


def test_weights_sum_to_one_at_scale():
    """Truncation must not leak mass, even for n in the hundreds of thousands."""
    for n, s in [(100000, 2), (100000, 50), (100000, 1000), (5000, 7)]:
        w = dnn_weights(n, s)
        assert abs(w.sum() - 1.0) < 1e-12, (n, s)
        assert np.all(w >= 0.0)
        # Weights decrease in rank: a nearer neighbour never counts for less.
        assert np.all(np.diff(w) <= 1e-18), (n, s)


def test_rejects_scale_outside_range():
    for bad in (0, -1, 11):
        try:
            dnn_weights(10, bad)
        except ValueError:
            continue
        raise AssertionError("dnn_weights accepted s=%r for n=10" % (bad,))


# --------------------------------------------------------------------------
# Two-scale combination
# --------------------------------------------------------------------------
def test_combination_cancels_the_leading_bias():
    for s1, dim in [(10, 2), (10, 5), (100, 3), (7, 1)]:
        s2 = 2 * s1
        c1, c2 = tdnn_combination(s1, s2, dim)
        assert abs(c1 + c2 - 1.0) < 1e-12
        a, b = float(s1) ** (-2.0 / dim), float(s2) ** (-2.0 / dim)
        assert abs(c1 * a + c2 * b) < 1e-12, (s1, dim)
        # One weight is negative: that is how the cancellation happens.
        assert min(c1, c2) < 0.0


def test_combination_rejects_equal_scales():
    try:
        tdnn_combination(10, 10, 3)
    except ValueError:
        return
    raise AssertionError("tdnn_combination accepted two equal scales")


def test_scale_from_k_is_monotone_and_bounded():
    n = 10000
    prev = None
    for k in (1, 10, 100, 1000, 5000, 10000):
        s = scale_from_k(n, k)
        assert 1 <= s <= n
        if prev is not None:
            assert s <= prev  # a wider neighbourhood means a smaller scale
        prev = s


# --------------------------------------------------------------------------
# Kernel weights
# --------------------------------------------------------------------------
def test_kernel_weights_normalise_and_decrease():
    d = np.sort(np.random.default_rng(0).random((20, 8)), axis=1)
    for kernel in ("tricube", "epanechnikov", "uniform"):
        w = kernel_weights(d, kernel=kernel)
        assert np.allclose(w.sum(axis=1), 1.0)
        if kernel != "uniform":
            assert np.all(np.diff(w, axis=1) <= 1e-12)


def test_kernel_weights_survive_coincident_points():
    """All-zero distances must not divide by zero."""
    w = kernel_weights(np.zeros((3, 5)), kernel="tricube")
    assert np.allclose(w.sum(axis=1), 1.0)
    assert np.all(np.isfinite(w))


def test_unknown_kernel_is_rejected():
    try:
        kernel_weights(np.ones((2, 2)), kernel="gaussian-ish")
    except ValueError:
        return
    raise AssertionError("kernel_weights accepted an unknown kernel")


# --------------------------------------------------------------------------
# The bags themselves
# --------------------------------------------------------------------------
def _toy(n=800, d=3, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.random((n, d)).astype("float32")
    y = (np.exp(1.2 * x[:, 0] * x[:, 1]) + 0.2 * rng.standard_normal(n)).astype(
        "float32"
    )
    return x, y, np.arange(n), np.arange(d)


def test_predictions_are_finite_and_in_range():
    x, y, rows, cols = _toy()
    xt = np.random.default_rng(9).random((50, x.shape[1])).astype("float32")
    for bag in (WnnBag(x, y, rows, cols), TdnnBag(x, y, rows, cols)):
        p = bag.predict(xt, 40)
        assert p.shape == (50,)
        assert np.all(np.isfinite(p))


def test_wnn_with_uniform_kernel_equals_plain_knn():
    """The weighting is the only difference; neutralise it and they coincide."""
    x, y, rows, cols = _toy()
    xt = np.random.default_rng(4).random((60, x.shape[1])).astype("float32")
    plain = KnnBag(x, y, rows, cols).predict(xt, 25)
    flat = WnnBag(x, y, rows, cols, kernel="uniform").predict(xt, 25)
    assert np.allclose(plain, flat, atol=1e-6)


def test_tuning_runs_and_returns_a_grid_value():
    x, y, rows, cols = _toy()
    grid = knnvs.k_grid(x.shape[0])
    for bag in (WnnBag(x, y, rows, cols), TdnnBag(x, y, rows, cols)):
        k = select_best_k_generic(bag, x, y, grid)
        assert k in set(int(g) for g in grid)


def test_harness_reproduces_the_published_pipeline():
    """The knn arm must be the published method, not a lookalike.

    Supports, smoothing parameters and predictions are compared against
    :func:`knnvs.initialize_knn` run on the same data with the same split.
    """
    from run_basenn import SCENARIOS, fit_pipeline, simulate

    cfg = SCENARIOS[3]
    rng = np.random.default_rng(12345)
    x, y = simulate(cfg, 4000, 10, rng)

    knna, fa, ka, _, knnv, fv, kv, _ = knnvs.initialize_knn(
        x, y, None, None, quantile=0.99
    )
    bag_a, fa2, ka2, _, bag_v, fv2, kv2, _ = fit_pipeline(
        "knn", x, y, knnvs.RANDOM_STATE_DEFAULT, 0.99
    )

    assert list(fa) == list(fa2)
    assert list(fv) == list(fv2)
    assert ka == ka2 and kv == kv2

    xt = rng.random((500, 10)).astype("float32")
    assert np.array_equal(knna.predict(xt, ka), bag_a.predict(xt, ka2))
    assert np.array_equal(knnv.predict(xt, kv), bag_v.predict(xt, kv2))


def test_selection_is_scored_without_the_fallback():
    """An empty rejection must score as a success, not as selecting everything.

    ``knnvs.select_features`` pads an empty selection with every feature so
    that the estimator has something to fit.  Scoring that padded set is what
    produced the recall 0 / FPR 1 of Scenario 9 that Reviewer 1 queried, so
    the runner scores the test's own decision instead.
    """
    from run_basenn import false_positive_rate, recall, tested_selection

    p, alpha = 10, 0.01
    # Nothing significant: the test rejects nothing, which for an empty true
    # support is the correct answer.
    none_significant = np.full(p, 0.9)
    sel = tested_selection(none_significant, alpha, p)
    assert sel.size == 0
    assert recall(sel, []) == 1.0
    assert false_positive_rate(sel, [], p) == 0.0

    # Contrast with what the fallback would have scored.
    padded = np.arange(p)
    assert false_positive_rate(padded, [], p) == 1.0

    # And the rule itself: strictly below alpha / p.
    pv = np.full(p, 0.5)
    pv[3] = alpha / p / 2.0
    pv[7] = alpha / p * 2.0
    assert list(tested_selection(pv, alpha, p)) == [3]


def test_resume_key_separates_scenarios():
    """Pooling two scenarios in one file must not make the second a no-op.

    The resume key is what decides whether a row is redone.  Leaving the
    scenario out of it silently skipped every cell of the second scenario
    when a pilot wrote both to one file, so the key is pinned here.
    """
    import csv as _csv
    import tempfile

    from run_basenn import HEADER, rows_already_done

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "pooled.csv")
        with open(path, "w", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(HEADER)
            row = dict.fromkeys(HEADER, 0)
            row.update(ARM="knn", SCENARIO=10, REP=0, N=5000, P=25)
            w.writerow([row[c] for c in HEADER])
        done = rows_already_done(path)

    assert ("knn", 10, 5000, 25, 0) in done
    # The same cell of a different scenario is NOT done.
    assert ("knn", 12, 5000, 25, 0) not in done


def test_resume_discards_an_unterminated_line():
    import tempfile

    from run_basenn import rows_already_done

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cut.csv")
        with open(path, "w") as fh:
            fh.write("ARM,SCENARIO,REP,N,P\n")
            fh.write("knn,10,0,5000,25\n")
            fh.write("wnn,10,0,5000,2")  # killed mid-write
        done = rows_already_done(path)

    assert ("knn", 10, 5000, 25, 0) in done
    assert len(done) == 1


def test_arms_of_a_replicate_see_identical_data():
    """The comparison is paired; the arm must not enter the seed."""
    from run_basenn import SCENARIOS, replicate_seed, simulate

    cfg = SCENARIOS[10]
    s1 = replicate_seed(10, 5000, 25, 7, "knn")
    s2 = replicate_seed(10, 5000, 25, 7, "tdnn")
    assert s1 == s2
    xa, ya = simulate(cfg, 500, 25, np.random.default_rng(s1))
    xb, yb = simulate(cfg, 500, 25, np.random.default_rng(s2))
    assert np.array_equal(xa, xb) and np.array_equal(ya, yb)
    # Different replicates must not collide.
    assert replicate_seed(10, 5000, 25, 8, None) != s1


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - report and continue
            failures += 1
            print("FAIL %-52s %s: %s" % (name, type(exc).__name__, exc))
        else:
            print("ok   %s" % name)
    print()
    print("%d failed" % failures if failures else "all tests passed")
    raise SystemExit(1 if failures else 0)
