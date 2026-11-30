import numpy as np
import pytest

from anthroreweight import percentile_error, weighted_quantile

P = np.arange(0, 101) / 100


def test_equal_weights_match_hazen():
    rng = np.random.default_rng(3)
    x = rng.normal(size=137)
    expected = np.quantile(x, P, method="hazen")
    np.testing.assert_allclose(weighted_quantile(x, P), expected, rtol=0, atol=1e-12)
    ones = np.ones(137)
    np.testing.assert_allclose(
        weighted_quantile(x, P, ones), expected, rtol=0, atol=1e-12
    )


def test_constant_weight_equals_unweighted():
    # A constant weight must change nothing. With the Hazen plotting position,
    # integer weights are not the same as replicating records, so that case is
    # not compared.
    rng = np.random.default_rng(4)
    x = np.round(rng.normal(size=40), 1)  # ties on purpose
    for k in (2, 5):
        np.testing.assert_allclose(
            weighted_quantile(x, P, np.full(40, k)),
            weighted_quantile(x, P),
            rtol=0,
            atol=1e-12,
        )


def test_weight_scale_invariance():
    rng = np.random.default_rng(6)
    x = rng.normal(size=50)
    w = rng.uniform(1, 3, size=50)
    np.testing.assert_allclose(
        weighted_quantile(x, P, w), weighted_quantile(x, P, 7.5 * w), atol=1e-12
    )


def test_hand_worked_example():
    # x = [1, 2, 4], w = [1, 1, 2]: W = 4, cumulative = [1, 2, 4],
    # positions = [0.5/4, 1.5/4, 3/4] = [0.125, 0.375, 0.75].
    # Q(0.25) lies halfway between 1 and 2 -> 1.5.
    # Q(0.5625) lies halfway between 2 and 4 -> 3.
    assert weighted_quantile([1, 2, 4], 0.25, [1, 1, 2]) == pytest.approx(1.5)
    assert weighted_quantile([4, 1, 2], 0.5625, [2, 1, 1]) == pytest.approx(3.0)


def test_end_behaviour():
    x = [3.0, 1.0, 2.0]  # positions 1/6, 1/2, 5/6
    assert weighted_quantile(x, 0.0) == 1.0
    assert weighted_quantile(x, 0.1) == 1.0
    assert weighted_quantile(x, 1 / 6) == 1.0
    assert weighted_quantile(x, 0.9) == 3.0
    assert weighted_quantile(x, 1.0) == 3.0


def test_zero_weights_are_dropped():
    x = [0.0, 1.0, 2.0, 100.0]
    got = weighted_quantile(x, P, [0, 1, 1, 0])
    np.testing.assert_allclose(got, weighted_quantile([1.0, 2.0], P))
    assert weighted_quantile(x, 1.0, [0, 1, 1, 0]) == 2.0


def test_scalar_and_array_return_types():
    assert isinstance(weighted_quantile([1.0, 2.0], 0.5), float)
    out = weighted_quantile([1.0, 2.0], [0.2, 0.8])
    assert isinstance(out, np.ndarray)
    assert out.shape == (2,)


def test_single_value():
    assert weighted_quantile([5.0], 0.3) == 5.0


@pytest.mark.parametrize(
    ("x", "p", "w"),
    [
        ([1.0, 2.0], 1.1, None),
        ([1.0, 2.0], -0.1, None),
        ([1.0, 2.0], np.nan, None),
        ([1.0, 2.0], 0.5, [1.0, -1.0]),
        ([1.0, 2.0], 0.5, [0.0, 0.0]),
        ([1.0, 2.0], 0.5, [1.0]),
        ([1.0, 2.0], 0.5, [1.0, np.inf]),
        ([1.0, np.nan], 0.5, None),
        ([], 0.5, None),
    ],
)
def test_quantile_validation(x, p, w):
    with pytest.raises(ValueError):
        weighted_quantile(x, p, w)


def test_percentile_error_zero_for_same_sample():
    rng = np.random.default_rng(5)
    x = rng.normal(size=200)
    w = rng.uniform(1, 2, size=200)
    err = percentile_error(x, w, x, w)
    assert err.errors.shape == (99,)
    assert err.mean == 0.0
    assert err.sd == 0.0
    assert err.max == 0.0


def test_percentile_error_shift():
    x = np.arange(100.0)
    err = percentile_error(x, None, x + 2.0, None)
    np.testing.assert_allclose(err.errors, 2.0)
    assert err.mean == pytest.approx(2.0)
    assert err.sd == pytest.approx(0.0, abs=1e-12)
    assert err.max == pytest.approx(2.0)


def test_percentile_error_sd_uses_ddof_1():
    err = percentile_error([0.0, 1.0], None, [0.0, 1.0], None, probs=[0.1, 0.9])
    assert err.errors.shape == (2,)
    # Equal samples -> zero errors; check ddof via a known pair of errors.
    err = percentile_error([0.0, 10.0], None, [1.0, 13.0], None, probs=[0.0, 1.0])
    np.testing.assert_allclose(err.errors, [1.0, 3.0])
    assert err.sd == pytest.approx(np.sqrt(2.0))


def test_probs_are_keyword_only():
    with pytest.raises(TypeError):
        percentile_error([0.0, 1.0], None, [0.0, 1.0], None, [0.5])


def test_percentile_error_is_symmetric():
    a, wa = [0.0, 1.0, 5.0], [1.0, 2.0, 1.0]
    b, wb = [0.5, 2.0, 3.0], [1.0, 1.0, 3.0]
    one = percentile_error(a, wa, b, wb)
    two = percentile_error(b, wb, a, wa)
    np.testing.assert_array_equal(one.errors, two.errors)


def test_percentages_are_refused():
    with pytest.raises(ValueError, match="not percentages"):
        weighted_quantile([1.0, 2.0], 50)


def test_an_r_integer_na_is_refused():
    with pytest.raises(ValueError, match="missing or infinite"):
        weighted_quantile([170, np.iinfo(np.int32).min, 180], 0.5)
    with pytest.raises(ValueError, match="missing or infinite"):
        percentile_error([170, 180], None, [175, np.iinfo(np.int32).min], None)


def test_missing_values_are_counted():
    with pytest.raises(ValueError, match="x has 2 missing"):
        weighted_quantile([1.0, np.nan, 3.0, np.nan], 0.5)


def test_percentile_error_prints_one_line():
    error = percentile_error([1.0, 2.0, 3.0], None, [1.0, 2.0, 3.0], None)
    assert repr(error) == "PercentileError: mean 0, sd 0, max 0 (99 percentiles)"
