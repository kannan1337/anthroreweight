"""Nearest-neighbour reweighting.

The method notes define the steps and the symbols used below:
https://github.com/kannan1337/anthroreweight/blob/main/docs/method.md.
All indices returned by this module are 0-based.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

#: Rough upper bound on the elements of one temporary distance block, to bound memory.
_CHUNK_SIZE = 4_000_000

#: An R integer ``NA`` reaches Python as the smallest 32-bit integer; read as missing.
_R_INTEGER_NA = float(np.iinfo(np.int32).min)


def _missing(arr: NDArray[np.float64]) -> NDArray[np.bool_]:
    """``True`` where a value is NaN, infinite or an R integer ``NA``."""
    return ~np.isfinite(arr) | (arr == _R_INTEGER_NA)


@dataclass(frozen=True, eq=False, repr=False)
class ReweightResult:
    """Weights and diagnostics from ``reweight``. Printing it shows a summary.

    Attributes
    ----------
    weights : ndarray of float, shape (n_d,)
        Weight of each detailed record, in the order the records were given.
        The weights sum to the total of the reference weights.
    match_of_reference : ndarray of int, shape (n_r,)
        Position of the nearest detailed record for each reference record.
    match_distance : ndarray of float, shape (n_r,)
        Scaled distance from each reference record to that detailed record.
    bin_of_detailed : ndarray of int, shape (n_d,)
        Bin of each detailed record, named by the position of the matched
        detailed record it formed around.
    scale : ndarray of float, shape (d,)
        Scale used for each common measure.

    Notes
    -----
    Positions count from 0.
    """

    weights: NDArray[np.float64]
    bin_of_detailed: NDArray[np.intp]
    match_of_reference: NDArray[np.intp]
    match_distance: NDArray[np.float64]
    scale: NDArray[np.float64]

    def __repr__(self) -> str:
        n_d, ess = self.weights.size, self.effective_sample_size
        total = float(self.weights.sum())
        shown = f"{total:,.0f}" if total >= 1000 else f"{total:.4g}"
        median, p95, top = np.quantile(self.match_distance, [0.5, 0.95, 1.0])
        return (
            "ReweightResult\n"
            f"  detailed records       {n_d}\n"
            f"  reference records      {self.match_distance.size}\n"
            f"  sum of weights         {shown}\n"
            f"  bins                   {self.n_bins}\n"
            f"  effective sample size  {ess:.1f} ({ess / n_d:.0%} of {n_d})\n"
            f"  match distance         median {median:.3f}, "
            f"95th percentile {p95:.3f}, max {top:.3f}"
        )

    @property
    def matched(self) -> NDArray[np.bool_]:
        """True for detailed records that are the nearest to a reference record."""
        return self.bin_of_detailed == np.arange(self.bin_of_detailed.size)

    @property
    def n_bins(self) -> int:
        """Number of bins, which equals the number of matched detailed records."""
        return len(np.unique(self.bin_of_detailed))

    @property
    def effective_sample_size(self) -> float:
        """Kish effective sample size, ``(sum w)^2 / sum w^2``."""
        w = self.weights
        return float(w.sum() ** 2 / np.dot(w, w))


def _labels(a: object) -> list[object] | None:
    columns = getattr(a, "columns", None)
    return None if columns is None else list(columns)


def _check_labels(detailed: object, reference: object) -> None:
    """Refuse two tables whose column labels differ: columns match by position."""
    ld, lr = _labels(detailed), _labels(reference)
    if ld is not None and lr is not None and ld != lr:
        raise ValueError(
            f"detailed and reference columns differ: {ld} and {lr}; "
            "both tables need the same column names in the same order"
        )


def _as_matrix(a: ArrayLike, name: str) -> NDArray[np.float64]:
    try:
        arr = np.asarray(a, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} could not be read as numbers ({exc}): pass only numeric "
            "columns, and drop records with missing values"
        ) from exc
    if arr.ndim <= 1:  # one measure; R passes a vector of length one as a number
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got {arr.ndim} dimensions")
    if arr.shape[0] < 1:
        raise ValueError(f"{name} must contain at least one record")
    if arr.shape[1] < 1:
        raise ValueError(f"{name} must contain at least one column")
    bad = np.any(_missing(arr), axis=1)
    if bad.any():
        raise ValueError(
            f"{name} has {int(bad.sum())} record(s) with missing or infinite "
            f"values (first at position {int(np.flatnonzero(bad)[0])}); "
            "drop them first"
        )
    return arr


def _resolve_scale(
    scale: ArrayLike | None, reference: NDArray[np.float64]
) -> NDArray[np.float64]:
    d = reference.shape[1]
    if scale is None:
        s = reference.max(axis=0) - reference.min(axis=0)
        if np.any(s <= 0):
            bad = np.flatnonzero(s <= 0).tolist()
            raise ValueError(
                f"reference column(s) {bad} have zero range; pass an explicit scale"
            )
        return s
    s = np.atleast_1d(np.asarray(scale, dtype=np.float64))
    if s.shape != (d,):
        raise ValueError(f"scale needs one value per column ({d}), got {s.size}")
    if not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("scale must be finite and strictly positive")
    return s


def _resolve_weights(weights: ArrayLike | None, n_r: int) -> NDArray[np.float64]:
    if weights is None:
        return np.ones(n_r)
    try:
        v = np.asarray(weights, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "reference_weights could not be read as numbers: pass numeric "
            "weights, and drop records with missing weights"
        ) from exc
    if v.ndim == 2 and v.shape[1] == 1:  # a one-column table
        v = v[:, 0]
    if v.shape != (n_r,):
        raise ValueError(
            f"reference_weights needs one value per reference record ({n_r}), "
            f"got {v.size}; the detailed sample goes first and the reference "
            "data second"
        )
    bad = ~np.isfinite(v) | (v <= 0)
    if bad.any():
        raise ValueError(
            f"reference_weights has {int(bad.sum())} value(s) that are missing, "
            "infinite, zero or negative (first at position "
            f"{int(np.flatnonzero(bad)[0])}); survey weights must be positive"
        )
    return v


def _warn_if_apart(
    det: NDArray[np.float64], ref: NDArray[np.float64], labels: list[object] | None
) -> None:
    """Warn when, on some measure, each median lies outside the other's range.

    That is the usual sign of mixed units (for example stature in mm against
    cm), which otherwise gives a few large bins and no error. Samples that
    merely overlap poorly do not trigger it; the match distances show those.
    """
    for j in range(det.shape[1]):
        d, r = det[:, j], ref[:, j]
        md, mr = float(np.median(d)), float(np.median(r))
        if not (r.min() <= md <= r.max()) and not (d.min() <= mr <= d.max()):
            measure = labels[j] if labels else f"column {j}"
            warnings.warn(
                f"{measure}: the detailed median ({md:.4g}) lies outside "
                f"the reference data's range and the reference median ({mr:.4g}) "
                "outside the detailed sample's; check that both samples use the "
                "same units",
                UserWarning,
                stacklevel=3,
            )


def _nearest(
    queries: NDArray[np.float64],
    candidates: NDArray[np.float64],
    scale: NDArray[np.float64],
    chunk_size: int,
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Nearest candidate for each query row, lowest index winning ties.

    The distance is built column by column with a plain accumulator instead
    of a reduction over the column axis. NumPy reductions may sum pairwise,
    which changes the last bits and could flip an exact tie.
    """
    n_q, d = queries.shape
    n_c = candidates.shape[0]
    rows = max(1, chunk_size // n_c)
    index = np.empty(n_q, dtype=np.intp)
    dist = np.empty(n_q, dtype=np.float64)
    for start in range(0, n_q, rows):
        stop = min(start + rows, n_q)
        acc = np.zeros((stop - start, n_c), dtype=np.float64)
        for j in range(d):
            diff = (queries[start:stop, j, None] - candidates[None, :, j]) / scale[j]
            acc += diff * diff
        np.sqrt(acc, out=acc)
        # argmin returns the first minimum, which is the lowest-index rule.
        idx = np.argmin(acc, axis=1)
        index[start:stop] = idx
        dist[start:stop] = acc[np.arange(stop - start), idx]
    return index, dist


def reweight(
    detailed: ArrayLike,
    reference: ArrayLike,
    reference_weights: ArrayLike | None,
    *,
    scale: ArrayLike | None = None,
) -> ReweightResult:
    """Weight a detailed sample to a survey of the target population.

    Parameters
    ----------
    detailed : array_like, shape (n_d, d)
        The sample to be weighted: one row per person, one column per
        measurement used for the weighting. A 1-D input is one measurement.
    reference : array_like, shape (n_r, d)
        The survey, with the same measurements in the same order and units.
        Columns are matched by position; two pandas tables with different
        column labels are refused.
    reference_weights : array_like, shape (n_r,), or None
        Survey weights, finite and positive. ``None`` counts every reference
        record once; pass it only when the survey has no weights.
    scale : array_like, shape (d,), optional
        Scale of each measure in the distance, positive. Default: the range of
        the reference data.

    Returns
    -------
    ReweightResult
        The weights, in the order of ``detailed``, and the diagnostics.

    Raises
    ------
    ValueError
        If the columns differ, values are missing or not numeric, an input is
        empty, a weight or scale is not positive, or a reference column has
        zero range and no scale is given.

    Warns
    -----
    UserWarning
        If, on some measure, the median of each input lies outside the range
        of the other, the usual sign of mixed units.

    Examples
    --------
    Stature (cm) and body mass (kg) of four people, weighted to a survey of two:

    >>> from anthroreweight import reweight
    >>> detailed = [[170, 70], [180, 85], [160, 55], [175, 90]]
    >>> reference = [[172, 72], [178, 88]]
    >>> result = reweight(detailed, reference, [1200, 800])
    >>> result.weights.tolist()
    [600.0, 400.0, 600.0, 400.0]
    """
    _check_labels(detailed, reference)
    det = _as_matrix(detailed, "detailed")
    ref = _as_matrix(reference, "reference")
    if det.shape[1] != ref.shape[1]:
        raise ValueError(
            "detailed and reference must have the same number of columns, "
            f"got {det.shape[1]} and {ref.shape[1]}"
        )
    v = _resolve_weights(reference_weights, ref.shape[0])
    s = _resolve_scale(scale, ref)
    _warn_if_apart(det, ref, _labels(reference) or _labels(detailed))
    n_d = det.shape[0]

    # Step 1: nearest detailed record for every reference record.
    match, match_dist = _nearest(ref, det, s, _CHUNK_SIZE)
    matched = np.zeros(n_d, dtype=bool)
    matched[match] = True

    # Step 3: every unmatched detailed record joins the bin of its nearest
    # matched detailed record. The candidates are in ascending index order, so
    # a tie goes to the lowest index, as everywhere else.
    bin_of = np.arange(n_d, dtype=np.intp)
    lone = np.flatnonzero(~matched)
    if lone.size:
        seeds = np.flatnonzero(matched)
        d_idx, _ = _nearest(det[lone], det[seeds], s, _CHUNK_SIZE)
        bin_of[lone] = seeds[d_idx]

    # Steps 4 and 5: bincount adds in reference order, as the method notes require.
    totals = np.bincount(match, weights=v, minlength=n_d)
    counts = np.bincount(bin_of, minlength=n_d)
    weights = totals[bin_of] / counts[bin_of]

    return ReweightResult(
        weights=weights,
        bin_of_detailed=bin_of,
        match_of_reference=match,
        match_distance=match_dist,
        scale=s,
    )
