"""Alternative nearest-neighbour base learners for the VS-k-NN pipeline.

The pipeline of :func:`knnvs.initialize_knn` fits the conditional mean with a
plain k-NN average and then fits the conditional variance on the squared
residuals of that fit.  Nothing in it requires the mean to come from a plain
average, and this module supplies two drop-in replacements so that the
contribution of the selection step can be separated from the contribution of
the base learner:

``WnnBag``
    Weighted k-NN in the sense of Mack (1980): the same k neighbours, averaged
    with kernel weights that decrease with distance instead of uniformly.

``TdnnBag``
    The two-scale distributional nearest-neighbour estimator of Demirkaya,
    Fan, Gao, Lv, Vossler and Wang (JASA 119(545):297-307, 2024; arXiv
    1808.08469).

Both subclass :class:`knnvs.KnnBag`, so they reuse its FAISS index, its column
selection and its ``obtain_neighbors``.  Only the way the retrieved neighbours
are combined changes.  Both keep the signature ``predict(x, k)``, where ``k``
is the *effective* number of neighbours, so the three arms of the experiment
are tuned over one and the same grid; ``TdnnBag`` converts that number into
the subsampling scale it actually uses.

Why the distributional estimator is cheap here
----------------------------------------------
The DNN estimator with subsampling scale ``s`` averages the 1-nearest
neighbour of every size-``s`` subset of the sample.  Enumerating the subsets is
impossible, but it is not necessary: the i-th nearest neighbour overall is the
1-NN of a uniformly drawn size-``s`` subset exactly when it is in the subset
and all i-1 closer points are not, which happens with probability

    w_i(s) = C(n-i, s-1) / C(n, s),      i = 1, ..., n-s+1.

So DNN is itself a weighted nearest-neighbour average, computable from one
ordered retrieval.  The weights decay fast in i, which is what makes the
truncation in :func:`dnn_weights` safe rather than merely convenient.
"""

from typing import Optional, Tuple

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln

from knnvs import KnnBag

__all__ = [
    "dnn_weights",
    "tdnn_combination",
    "kernel_weights",
    "WnnBag",
    "TdnnBag",
    "scale_from_k",
    "select_best_k_generic",
]

# Mass of the DNN weight sequence that the truncated vector must capture.
WEIGHT_TOL = 1e-10
# Ratio between the two subsampling scales of the TDNN estimator.
DEFAULT_SCALE_RATIO = 2


def dnn_weights(
    n: int, s: int, tol: float = WEIGHT_TOL, max_k: Optional[int] = None
) -> npt.NDArray[np.float64]:
    """Weights of the DNN estimator with subsampling scale ``s``.

    Returns ``w`` with ``w[i-1] = C(n-i, s-1) / C(n, s)``, truncated at the
    first index beyond which the remaining mass is below ``tol`` and then
    renormalised to sum to one.

    Parameters
    ----------
    n : int
        Number of training points.
    s : int
        Subsampling scale, between 1 and n.  ``s=1`` gives the global mean and
        ``s=n`` gives the 1-nearest-neighbour rule.
    tol : float
        Tail mass that may be discarded before renormalising.
    max_k : int, optional
        Hard ceiling on the length of the returned vector, for callers that
        cannot retrieve more neighbours than that.  When the ceiling bites,
        the discarded mass may exceed ``tol``; the weights are renormalised
        regardless, so the result stays a weighted average.

    Raises
    ------
    ValueError
        If ``s`` is outside ``[1, n]``.
    """
    n = int(n)
    s = int(s)
    if not 1 <= s <= n:
        raise ValueError(f"s must satisfy 1 <= s <= n = {n}, got {s}")

    i_max = n - s + 1
    log_denom = gammaln(n + 1) - gammaln(s + 1) - gammaln(n - s + 1)

    def block(upto: int) -> npt.NDArray[np.float64]:
        i = np.arange(1, upto + 1, dtype=np.float64)
        log_num = gammaln(n - i + 1) - gammaln(s) - gammaln(n - i - s + 2)
        return np.exp(log_num - log_denom)

    # The weights decay like (1 - i/n)^(s-1), so a few multiples of n/s hold
    # essentially all of the mass; start there and grow only if needed.
    ceiling = i_max if max_k is None else min(i_max, max(1, int(max_k)))
    k = min(ceiling, max(16, int(np.ceil(30.0 * n / s))))
    while True:
        w = block(k)
        if w.sum() >= 1.0 - tol or k >= ceiling:
            break
        k = min(ceiling, 2 * k)

    total = w.sum()
    if total <= 0.0:
        raise ValueError(f"degenerate DNN weights for n={n}, s={s}")
    return w / total


def tdnn_combination(s1: int, s2: int, dim: int) -> Tuple[float, float]:
    """Mixing weights that cancel the leading bias of two DNN scales.

    The bias of DNN with scale ``s`` is of order ``s**(-2/dim)`` under the
    second-order smoothness used in the source paper.  Writing
    ``a = s1**(-2/dim)`` and ``b = s2**(-2/dim)``, the pair ``(c1, c2)`` with
    ``c1 + c2 = 1`` and ``c1 a + c2 b = 0`` is the Richardson extrapolation
    that removes that term, leaving the higher-order one.

    Parameters
    ----------
    s1, s2 : int
        The two subsampling scales; they must differ.
    dim : int
        Dimension the estimator actually works in, i.e. the number of
        *selected* covariates, not the ambient p.  This matters: selection
        lowers the exponent that drives the extrapolation.

    Returns
    -------
    (c1, c2)
        Weights for ``DNN(s1)`` and ``DNN(s2)``.  One of them is negative;
        that is the point of the construction, not a bug.

    Raises
    ------
    ValueError
        If the scales coincide or ``dim`` is not positive.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    if int(s1) == int(s2):
        raise ValueError("the two subsampling scales must differ")
    a = float(s1) ** (-2.0 / dim)
    b = float(s2) ** (-2.0 / dim)
    if a == b:
        raise ValueError(
            f"scales {s1} and {s2} are indistinguishable in dimension {dim}"
        )
    c1 = b / (b - a)
    c2 = a / (a - b)
    return c1, c2


def kernel_weights(
    distances: npt.NDArray[np.float64], kernel: str = "tricube"
) -> npt.NDArray[np.float64]:
    """Row-wise kernel weights for weighted k-NN (Mack, 1980).

    Distances are rescaled by the furthest retained neighbour of each row, so
    the weighting adapts to the local neighbourhood radius, and the result is
    normalised to sum to one along each row.

    Parameters
    ----------
    distances : np.ndarray of shape (n_queries, k)
        Euclidean distances to the k retained neighbours, ascending.
    kernel : {"tricube", "epanechnikov", "uniform"}
        Weight function of the rescaled distance.

    Raises
    ------
    ValueError
        If the kernel name is not recognised.
    """
    d = np.asarray(distances, dtype=np.float64)
    # Rescale by the furthest neighbour; guard rows where every distance is 0
    # (duplicated points), which would otherwise divide by zero.
    dmax = d[:, -1][:, None]
    u = np.where(dmax > 0, d / np.where(dmax > 0, dmax, 1.0), 0.0)

    if kernel == "tricube":
        w = (1.0 - np.clip(u, 0.0, 1.0) ** 3) ** 3
    elif kernel == "epanechnikov":
        w = 1.0 - np.clip(u, 0.0, 1.0) ** 2
    elif kernel == "uniform":
        w = np.ones_like(u)
    else:
        raise ValueError(
            f"unknown kernel {kernel!r}; expected tricube, epanechnikov or uniform"
        )

    total = w.sum(axis=1, keepdims=True)
    # A row whose weights all vanish (every neighbour at the cut-off radius)
    # falls back to the uniform average rather than producing a NaN.
    degenerate = total[:, 0] <= 0
    if degenerate.any():
        w[degenerate] = 1.0
        total = w.sum(axis=1, keepdims=True)
    return w / total


def scale_from_k(n: int, k: int) -> int:
    """Subsampling scale whose DNN weights span about ``k`` neighbours.

    The 1-NN of a random size-``s`` subset sits around rank ``n/s`` in the
    full ordering, so ``s = n/k`` makes DNN smooth over roughly the same
    neighbourhood as a k-NN average.  This is what lets the three arms of the
    experiment share one grid.
    """
    n = int(n)
    k = int(k)
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    return int(min(n, max(1, round(float(n) / k))))


def select_best_k_generic(
    bag: "_NeighbourMixin",
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    grid: Optional[npt.NDArray[np.intp]] = None,
) -> int:
    """Leave-one-out choice of k for a bag that combines neighbours its own way.

    This is the counterpart of :func:`knnvs.select_best_k` for base learners
    whose prediction is not a running mean, so the cumulative-mean shortcut
    used there does not apply.  Neighbours are retrieved once for the largest
    candidate and every k is then evaluated on the same retrieval.

    Tuning each arm separately is not a refinement but a requirement: kernel
    weighting and two-scale extrapolation both shift the bias-variance
    balance towards wider neighbourhoods, and scoring them at the k that
    suits a plain average understates them by a wide margin.

    Parameters
    ----------
    bag : WnnBag or TdnnBag
        Model built on ``(x, y)`` in that row order — the row index is how a
        point is recognised and excluded from its own prediction.
    x, y : np.ndarray
        The data the bag was built on.
    grid : np.ndarray, optional
        Candidate k values; defaults to :func:`knnvs.k_grid`.

    Raises
    ------
    ValueError
        If the grid is empty, holds values below 1, or offers no candidate
        the index can honour.
    """
    from knnvs import k_grid  # local import: avoids a cycle at module load

    if grid is None:
        grid = k_grid(bag.n_train)
    grid = np.asarray(grid, dtype=np.intp)
    if grid.size == 0:
        raise ValueError("grid must contain at least one candidate k")
    if grid.min() < 1:
        raise ValueError("grid values must be >= 1")

    k_ceiling = bag.n_train - 1
    grid = grid[grid <= k_ceiling]
    if grid.size == 0:
        raise ValueError(
            f"no candidate k is feasible: only {k_ceiling} neighbours are available"
        )

    kmax = int(grid.max())
    idx, dist = bag.obtain_neighbors_with_distances(x, kmax + 1)

    # Drop the query point wherever FAISS placed it, exactly as
    # knnvs.select_best_k does: float32 round-off can tie several neighbours
    # at distance 0, so column 0 is not reliably the point itself.
    row = np.arange(idx.shape[0])
    is_self = idx == row[:, None]
    drop = np.where(is_self.any(axis=1), is_self.argmax(axis=1), kmax)
    keep = np.arange(kmax)[None, :] + (np.arange(kmax)[None, :] >= drop[:, None])
    idx = np.take_along_axis(idx, keep, axis=1)
    dist = np.take_along_axis(dist, keep, axis=1)

    y_neighbors = y[idx]
    best_k, best_err = int(grid[0]), np.inf
    for k in grid:
        k = int(k)
        pred = bag.combine(y_neighbors[:, :k], dist[:, :k])
        err = float(np.mean((y - pred) ** 2))
        if err < best_err:
            best_err, best_k = err, k
    return best_k


class _NeighbourMixin(KnnBag):
    """Shared retrieval returning both indices and Euclidean distances."""

    def obtain_neighbors_with_distances(
        self, x: npt.NDArray[np.float64], k: int = 10
    ) -> Tuple[npt.NDArray[np.intp], npt.NDArray[np.float64]]:
        """Indices and Euclidean distances of the k nearest neighbours.

        FAISS ``IndexFlatL2`` reports *squared* distances; they are rooted
        here so that callers get the metric they expect.  Tiny negative values
        produced by the float32 expansion of the squared norm are clipped to
        zero before the square root.
        """
        if k <= 0:
            raise ValueError(f"k must be greater than 0, got {k}")
        if not isinstance(x, np.ndarray):
            raise TypeError(f"x must be a numpy array, got {type(x).__name__}")
        xt = np.ascontiguousarray(x[:, self._selected_cols].astype(np.float32))
        d2, idx = self._index.search(xt, k=int(k))
        return idx, np.sqrt(np.maximum(d2.astype(np.float64), 0.0))

    def _capped(self, k: int) -> int:
        """Largest usable neighbour count, with the index size as ceiling."""
        return int(min(max(1, int(k)), self.n_train))


class WnnBag(_NeighbourMixin):
    """Weighted k-NN regression (Mack, 1980).

    Identical to :class:`knnvs.KnnBag` except that the k retrieved neighbours
    are averaged with kernel weights decreasing in distance.  ``kernel`` is
    fixed at construction so that the object stays a drop-in replacement whose
    ``predict`` takes only ``(x, k)``.
    """

    def __init__(self, *args, kernel: str = "tricube", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Reject an unknown kernel now rather than on the first prediction.
        kernel_weights(np.ones((1, 2)), kernel=kernel)
        self.kernel = kernel

    def combine(
        self,
        y_neighbors: npt.NDArray[np.float64],
        distances: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Kernel-weighted average of the supplied neighbour responses."""
        w = kernel_weights(distances, kernel=self.kernel)
        return np.einsum("ij,ij->i", w, y_neighbors)

    def predict(
        self, x: npt.NDArray[np.float64], k: int = 10
    ) -> npt.NDArray[np.float64]:
        """Kernel-weighted average of the k nearest neighbours' responses."""
        k = self._capped(k)
        idx, dist = self.obtain_neighbors_with_distances(x, k)
        return self.combine(self._y[idx], dist)


class TdnnBag(_NeighbourMixin):
    """Two-scale distributional nearest neighbours (Demirkaya et al., 2024).

    ``predict(x, k)`` reads ``k`` as the effective neighbourhood size, maps it
    to a subsampling scale with :func:`scale_from_k`, and combines that scale
    with ``ratio * s`` so as to cancel the leading bias term.

    The dimension entering the extrapolation is the number of selected
    columns, which is the dimension the estimator really operates in.
    """

    def __init__(self, *args, ratio: int = DEFAULT_SCALE_RATIO, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if int(ratio) < 2:
            raise ValueError(f"ratio must be at least 2, got {ratio}")
        self.ratio = int(ratio)

    def weight_vector(self, k: int) -> npt.NDArray[np.float64]:
        """Combined TDNN weights over the ordered neighbours, for a given k.

        The two scales produce weight vectors of different lengths; the
        shorter is zero-padded before combining.  The result sums to one but
        is *not* non-negative, which is exactly how the bias term cancels.
        """
        n = self.n_train
        s1 = scale_from_k(n, k)
        s2 = min(n, max(s1 + 1, s1 * self.ratio))
        if s1 == s2:
            # Only possible when s1 is already n: both scales are the 1-NN
            # rule and no extrapolation is available.
            return dnn_weights(n, s1)

        dim = int(self._x.shape[1])
        c1, c2 = tdnn_combination(s1, s2, dim)
        w1 = dnn_weights(n, s1)
        w2 = dnn_weights(n, s2)
        m = max(w1.size, w2.size)
        out = np.zeros(m, dtype=np.float64)
        out[: w1.size] += c1 * w1
        out[: w2.size] += c2 * w2
        return out

    def combine(
        self,
        y_neighbors: npt.NDArray[np.float64],
        distances: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """TDNN average over the supplied neighbours.

        ``distances`` is accepted for interface symmetry with
        :meth:`WnnBag.combine` and ignored: the DNN weights depend on rank,
        not on distance.  The number of columns supplied fixes the effective
        neighbourhood, so the weight vector is built for that width.
        """
        k = y_neighbors.shape[1]
        w = self._normalised_weights(k)
        return y_neighbors[:, : w.size] @ w

    def _normalised_weights(self, k: int) -> npt.NDArray[np.float64]:
        """TDNN weights truncated to what the index can supply, summing to 1."""
        w = self.weight_vector(k)
        w = w[: self._capped(min(w.size, k))]
        total = w.sum()
        if total == 0.0:
            raise ValueError("TDNN weights cancelled exactly; widen the grid")
        return w / total

    def predict(
        self, x: npt.NDArray[np.float64], k: int = 10
    ) -> npt.NDArray[np.float64]:
        """TDNN prediction at each row of ``x``."""
        w = self._normalised_weights(k)
        idx, _ = self.obtain_neighbors_with_distances(x, w.size)
        return self._y[idx] @ w
