"""Weighted quantiles and percentile error (method notes, §5 and §6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from anthroreweight.core import _missing


def weighted_quantile(
    x: ArrayLike,
    probs: ArrayLike,
    weights: ArrayLike | None = None,
) -> float | NDArray[np.float64]:
    """Quantiles (percentiles) of one measurement in a weighted sample.

    Parameters
    ----------
    x : array_like, shape (n,)
        The measurement, without missing values.
    probs : float or array_like
        Probabilities in [0, 1], such as 0.95 for the 95th percentile.
    weights : array_like, shape (n,), optional
        Weights, zero or positive, such as those from ``reweight``. Default:
        equal weights.

    Returns
    -------
    float or ndarray
        A float for a single probability, otherwise an array shaped like
        ``probs``.

    Notes
    -----
    Definition 5 of Hyndman and Fan (1996), the Hazen plotting position,
    extended to weights. With equal weights it equals NumPy's
    ``quantile(x, probs, method="hazen")``.

    Examples
    --------
    >>> from anthroreweight import weighted_quantile
    >>> weighted_quantile([350, 370, 390], [0.25, 0.75], [1, 1, 2]).tolist()
    [360.0, 390.0]
    """
    values = np.asarray(x, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("x must be a non-empty 1-D array: one measurement at a time")
    n_missing = int(np.count_nonzero(_missing(values)))
    if n_missing:
        raise ValueError(
            f"x has {n_missing} missing or infinite value(s); leave those records "
            "out of x and weights"
        )
    if weights is None:
        w = np.ones_like(values)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != values.shape:
            raise ValueError(
                f"weights must have the same shape as x: {w.shape} and {values.shape}"
            )
        if not np.all(np.isfinite(w)):
            raise ValueError("weights contain NaN or infinite values")
        if np.any(w < 0):
            raise ValueError("weights must not be negative")
    p = np.asarray(probs, dtype=np.float64)
    if not np.all((p >= 0) & (p <= 1)):  # also rejects NaN
        raise ValueError(
            "probs must lie in [0, 1]: probabilities, not percentages "
            "(0.95 for the 95th percentile)"
        )

    keep = w > 0
    values, w = values[keep], w[keep]
    if values.size == 0:
        raise ValueError("weights must have a positive total")

    order = np.argsort(values, kind="stable")
    values, w = values[order], w[order]
    position = (np.cumsum(w) - w / 2) / w.sum()
    xp = np.concatenate(([0.0], position, [1.0]))
    fp = np.concatenate(([values[0]], values, [values[-1]]))
    result = np.interp(p, xp, fp)
    return float(result) if p.ndim == 0 else result


@dataclass(frozen=True, eq=False, repr=False)
class PercentileError:
    """Absolute differences between two samples' percentiles.

    Attributes
    ----------
    mean : float
        Mean of the absolute errors.
    sd : float
        Sample standard deviation (divisor ``n - 1``).
    max : float
        Largest absolute error.
    errors : ndarray
        The absolute error at each probability.
    """

    mean: float
    sd: float
    max: float
    errors: NDArray[np.float64]

    def __repr__(self) -> str:
        return (
            f"PercentileError: mean {self.mean:.3g}, sd {self.sd:.3g}, "
            f"max {self.max:.3g} ({self.errors.size} percentiles)"
        )


def percentile_error(
    detailed_values: ArrayLike,
    detailed_weights: ArrayLike | None,
    reference_values: ArrayLike,
    reference_weights: ArrayLike | None,
    *,
    probs: ArrayLike | None = None,
) -> PercentileError:
    """How far the detailed sample's percentiles are from the reference data's.

    Parameters
    ----------
    detailed_values, reference_values : array_like
        One measurement, in each sample, without missing values.
    detailed_weights, reference_weights : array_like or None
        The weights from ``reweight`` and the survey weights. ``None`` means
        equal weights.
    probs : array_like, optional
        Probabilities to compare. Default: 0.01, 0.02, ..., 0.99.

    Returns
    -------
    PercentileError
        ``mean``, ``sd`` and ``max`` of the absolute differences, and the
        differences themselves in ``errors``.
    """
    if probs is None:
        probs = np.arange(1, 100) / 100
    p = np.atleast_1d(np.asarray(probs, dtype=np.float64))
    q_reference = weighted_quantile(reference_values, p, reference_weights)
    q_detailed = weighted_quantile(detailed_values, p, detailed_weights)
    errors = np.abs(np.asarray(q_reference) - np.asarray(q_detailed))
    sd = float(np.std(errors, ddof=1)) if errors.size > 1 else float("nan")
    return PercentileError(
        mean=float(errors.mean()), sd=sd, max=float(errors.max()), errors=errors
    )
