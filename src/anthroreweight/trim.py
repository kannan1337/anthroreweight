"""Trimming the detailed sample to the reference data's bounds (method notes, §4.1)."""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from anthroreweight.core import _as_matrix, _check_labels


def trim_mask(
    detailed: ArrayLike,
    reference: ArrayLike,
    tolerance: ArrayLike,
) -> NDArray[np.bool_]:
    """Flag the detailed records within the reference data's range plus a margin.

    This is the trimming step of Kumar and Parkinson (2018), applied before
    ``reweight``, which does not trim.

    Parameters
    ----------
    detailed : array_like, shape (n_d, d) or (n_d,)
        The detailed records, with the columns and units of ``reference``.
    reference : array_like, shape (n_r, d) or (n_r,)
        The reference records.
    tolerance : array_like, shape (d,)
        Margin added below the minimum and above the maximum of each reference
        column, in that column's own units, all ``>= 0``. There is no
        default; the user guide gives the paper's values.

    Returns
    -------
    ndarray of bool, shape (n_d,)
        ``True`` for records to keep. A record is kept when every column
        satisfies ``min(reference) - tolerance <= value <= max(reference) +
        tolerance``. Select with ``detailed[mask]``.

    Warns
    -----
    UserWarning
        When fewer than half of the detailed records are kept, often
        a sign of mixed units or of samples that barely overlap.

    Examples
    --------
    >>> import numpy as np
    >>> det = np.array([[150.0, 50.0], [175.0, 80.0], [185.0, 95.0]])
    >>> ref = np.array([[160.0, 60.0], [190.0, 100.0]])
    >>> trim_mask(det, ref, tolerance=[5.0, 5.0]).tolist()
    [False, True, True]
    """
    _check_labels(detailed, reference)
    d = _as_matrix(detailed, "detailed")
    r = _as_matrix(reference, "reference")
    if d.shape[1] != r.shape[1]:
        raise ValueError(
            "detailed and reference must have the same number of columns, "
            f"got {d.shape[1]} and {r.shape[1]}"
        )
    tol = np.atleast_1d(np.asarray(tolerance, dtype=np.float64))
    if tol.shape != (r.shape[1],):
        raise ValueError(
            f"tolerance needs one value per column ({r.shape[1]}), got {tol.size}"
        )
    if not np.all(np.isfinite(tol)) or np.any(tol < 0):
        raise ValueError("tolerance must be finite and non-negative")
    low = r.min(axis=0) - tol
    high = r.max(axis=0) + tol
    mask = np.all((d >= low) & (d <= high), axis=1)
    kept = int(mask.sum())
    if kept < d.shape[0] / 2:
        warnings.warn(
            f"trimming keeps {kept} of {d.shape[0]} detailed records; check that "
            "both samples use the same units",
            UserWarning,
            stacklevel=2,
        )
    return mask
