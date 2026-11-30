"""Tests for trim_mask (method.md section 4.1)."""

import warnings

import numpy as np
import pytest

from anthroreweight import reweight, trim_mask


def loop_trim(detailed, reference, tolerance):
    """The rule of method.md 4.1 as a plain loop."""
    keep = []
    for row in detailed:
        ok = True
        for j, value in enumerate(row):
            low = min(t[j] for t in reference) - tolerance[j]
            high = max(t[j] for t in reference) + tolerance[j]
            if not (low <= value <= high):
                ok = False
        keep.append(ok)
    return keep


def test_docstring_example():
    det = np.array([[150.0, 50.0], [175.0, 80.0], [185.0, 95.0]])
    ref = np.array([[160.0, 60.0], [190.0, 100.0]])
    assert trim_mask(det, ref, [5.0, 5.0]).tolist() == [False, True, True]


def test_bounds_are_inclusive():
    ref = np.array([[10.0], [20.0]])
    det = np.array([[8.0], [7.999], [22.0], [22.001]])
    assert trim_mask(det, ref, [2.0]).tolist() == [True, False, True, False]


def test_zero_tolerance_keeps_exact_range():
    ref = np.array([[1.0, 5.0], [3.0, 9.0]])
    det = np.array([[1.0, 9.0], [3.0, 5.0], [0.9, 7.0], [2.0, 9.1]])
    assert trim_mask(det, ref, [0.0, 0.0]).tolist() == [True, True, False, False]


def test_any_column_outside_trims_the_record():
    ref = np.array([[0.0, 0.0], [1.0, 1.0]])
    det = np.array([[0.5, 2.0], [2.0, 0.5], [0.5, 0.5]])
    with pytest.warns(UserWarning, match="keeps 1 of 3"):
        assert trim_mask(det, ref, [0.1, 0.1]).tolist() == [False, False, True]


def test_one_dimensional_inputs():
    with pytest.warns(UserWarning, match="keeps 1 of 3"):
        assert trim_mask([1.0, 5.0, 9.0], [4.0, 6.0], [1.0]).tolist() == [
            False,
            True,
            False,
        ]


@pytest.mark.filterwarnings("ignore:trimming keeps:UserWarning")
@pytest.mark.parametrize("seed", range(60))
def test_matches_plain_loop(seed):
    rng = np.random.default_rng(seed)
    d = int(rng.integers(1, 4))
    reference = np.round(rng.normal(0, 1, size=(int(rng.integers(2, 30)), d)), 1)
    detailed = np.round(rng.normal(0, 1.5, size=(int(rng.integers(1, 40)), d)), 1)
    tolerance = np.round(rng.uniform(0, 0.5, size=d), 1)
    expected = loop_trim(detailed.tolist(), reference.tolist(), tolerance.tolist())
    assert trim_mask(detailed, reference, tolerance).tolist() == expected


def test_trim_then_reweight_keeps_order_and_total():
    rng = np.random.default_rng(7)
    reference = np.round(rng.normal([175, 80], [7, 12], size=(200, 2)), 1)
    detailed = np.round(rng.normal([175, 80], [10, 18], size=(150, 2)), 1)
    weights = rng.uniform(1, 3, size=200)
    mask = trim_mask(detailed, reference, [2.0, 2.0])
    assert 0 < mask.sum() < len(detailed)
    kept = detailed[mask]
    np.testing.assert_array_equal(kept, detailed[np.flatnonzero(mask)])
    res = reweight(kept, reference, reference_weights=weights)
    assert res.weights.shape == (mask.sum(),)
    assert res.weights.sum() == pytest.approx(weights.sum(), rel=1e-12)


@pytest.mark.parametrize(
    "tolerance, message",
    [
        ([1.0], "one value per column"),
        ([1.0, -0.1], "non-negative"),
        ([1.0, np.nan], "non-negative"),
    ],
)
def test_invalid_tolerance(tolerance, message):
    with pytest.raises(ValueError, match=message):
        trim_mask([[1.0, 2.0]], [[1.0, 2.0], [2.0, 3.0]], tolerance)


def test_column_mismatch():
    with pytest.raises(ValueError, match="columns"):
        trim_mask([[1.0, 2.0]], [[1.0], [2.0]], [1.0])


def test_rejects_nan_data():
    with pytest.raises(ValueError, match="missing or infinite"):
        trim_mask([[np.nan, 2.0]], [[1.0, 2.0], [2.0, 3.0]], [1.0, 1.0])


def test_rejects_an_r_integer_na():
    det = np.array([[170, 70], [np.iinfo(np.int32).min, 80]], dtype=np.int32)
    with pytest.raises(ValueError, match="missing or infinite"):
        trim_mask(det, [[160, 60], [190, 100]], [5, 5])


def test_tables_with_different_column_labels_are_refused():
    pd = pytest.importorskip("pandas")
    det = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    with pytest.raises(ValueError, match="columns differ"):
        trim_mask(det, det[["b", "a"]], [1.0, 1.0])


def test_mixed_units_warn_when_most_records_are_trimmed():
    # Mass in pounds against kilograms: most detailed records fall outside the
    # reference range, and the samples' medians still overlap, so only the
    # share kept shows the mismatch.
    rng = np.random.default_rng(0)
    ref = np.c_[rng.normal(172, 8, 3000), rng.normal(82, 15, 3000)]
    det = np.c_[rng.normal(172, 8, 2000), rng.normal(82, 15, 2000) * 2.2046]
    with pytest.warns(UserWarning, match="same units"):
        keep = trim_mask(det, ref, [5.0, 5.0])
    assert keep.sum() < 1000


def test_trimming_that_keeps_most_records_does_not_warn():
    rng = np.random.default_rng(1)
    ref = np.c_[rng.normal(172, 8, 3000), rng.normal(82, 15, 3000)]
    det = np.c_[rng.normal(172, 8, 2000), rng.normal(82, 15, 2000)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        keep = trim_mask(det, ref, [5.0, 5.0])
    assert keep.sum() > 1000
