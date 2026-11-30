import warnings

import numpy as np
import pytest

from anthroreweight import ReweightResult, core, reweight


def test_unmatched_records_join_nearest_matched_bin():
    # D = [0, 10, 20, 30], R = [1, 29], scale 1, v = [1, 3].
    # m(R=1) = 0 and m(R=29) = 3, so the bins are seeded by records 0 and 3.
    # Record 1 (10): nearest matched record is 0 (distance 10, against 20) -> bin 0.
    # Record 2 (20): nearest matched record is 3 (distance 10, against 20) -> bin 3.
    # Bin 0: V = 1, N = 2 -> 0.5.  Bin 3: V = 3, N = 2 -> 1.5.
    res = reweight([0, 10, 20, 30], [1, 29], reference_weights=[1, 3], scale=[1])
    np.testing.assert_array_equal(res.match_of_reference, [0, 3])
    np.testing.assert_array_equal(res.bin_of_detailed, [0, 0, 3, 3])
    np.testing.assert_allclose(res.weights, [0.5, 0.5, 1.5, 1.5], rtol=0, atol=0)
    assert res.n_bins == 2
    np.testing.assert_allclose(res.match_distance, [1.0, 1.0])


def test_unmatched_record_joins_nearest_matched_detailed_record():
    # D = [0, 6, 10], R = [2.5, 10], scale 1, v = [1, 1]. m = [0, 2].
    # Record 1 (6) is unmatched. Its nearest matched detailed record is 10
    # (distance 4, against 6), so it joins bin 2, although the nearest
    # reference record, 2.5, belongs to bin 0.
    res = reweight([0, 6, 10], [2.5, 10], None, scale=[1])
    np.testing.assert_array_equal(res.match_of_reference, [0, 2])
    np.testing.assert_array_equal(res.bin_of_detailed, [0, 2, 2])
    np.testing.assert_array_equal(res.matched, [True, False, True])
    np.testing.assert_allclose(res.weights, [1.0, 0.5, 0.5])


def test_unmatched_tie_goes_to_lowest_index():
    # D = [0, 5, 10], R = [0, 10]: record 1 is 5 from both matched records
    # 0 and 2, so it joins bin 0. Bin 0: V = 1, N = 2. Bin 2: V = 1, N = 1.
    res = reweight([0, 5, 10], [0, 10], None, scale=[1])
    np.testing.assert_array_equal(res.bin_of_detailed, [0, 0, 2])
    np.testing.assert_allclose(res.weights, [0.5, 0.5, 1.0])


def test_tie_goes_to_lowest_index():
    # D = [0, 2], R = [1]: both detailed records are at distance 1, so index 0 wins.
    # Record 1 is unmatched, joins bin 0. V = 1, N = 2 -> weights 0.5 each.
    res = reweight([0, 2], [1], None, scale=[1])
    np.testing.assert_array_equal(res.match_of_reference, [0])
    np.testing.assert_array_equal(res.bin_of_detailed, [0, 0])
    np.testing.assert_allclose(res.weights, [0.5, 0.5])


def test_tie_between_reference_records_goes_to_lowest_index():
    # D = [0, 4, 2], R = [1, 3] (scale 1). Reference 1 is tied between D 0 and
    # D 2 -> record 0. Reference 3 is tied between D 1 and D 2 -> record 1.
    # Record 2 is unmatched; it is at distance 2 from both matched records 0
    # and 1 -> record 0, bin 0. Bin 0: V = 1, N = 2 -> 0.5. Bin 1: V = 1, N = 1 -> 1.
    res = reweight([0, 4, 2], [1, 3], None, scale=[1])
    np.testing.assert_array_equal(res.match_of_reference, [0, 1])
    np.testing.assert_array_equal(res.bin_of_detailed, [0, 1, 0])
    np.testing.assert_allclose(res.weights, [0.5, 1.0, 0.5])


def test_one_measure_default_scale_is_reference_range():
    # Default scale is the reference range, 29 - 1 = 28; the bins match the
    # unit-scale case because a single column only rescales distances.
    # Two bins with V = 1 and N = 2 each -> every weight is 0.5.
    res = reweight([0, 10, 20, 30], [1, 29], None)
    np.testing.assert_allclose(res.scale, [28.0])
    np.testing.assert_allclose(res.weights, [0.5, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(res.match_distance, [1 / 28, 1 / 28])


def test_more_detailed_than_reference_records():
    # D has 5 records, R has 2: D = [0, 1, 2, 10, 11], R = [0.4, 10.7].
    # m = [0, 4] (10.7 is 0.3 from 11 and 0.7 from 10).
    # Unmatched 1 and 2 are nearer record 0 than record 4 -> bin 0; unmatched 3
    # (10) is 1 from record 4 and 10 from record 0 -> bin 4.
    # Bin 0: V = 1, N = 3 -> 1/3. Bin 4: V = 1, N = 2 -> 1/2.
    res = reweight([0, 1, 2, 10, 11], [0.4, 10.7], None, scale=[1])
    np.testing.assert_array_equal(res.match_of_reference, [0, 4])
    np.testing.assert_array_equal(res.bin_of_detailed, [0, 0, 0, 4, 4])
    np.testing.assert_allclose(res.weights, [1 / 3] * 3 + [1 / 2] * 2)


def test_fewer_detailed_than_reference_records():
    # D = [0, 10], R = [1, 2, 9, 11], scale 1: m = [0, 0, 1, 1].
    # Both detailed records are matched, so every bin is a single record with
    # V = 2: weights [2, 2], no unmatched records.
    res = reweight([0, 10], [1, 2, 9, 11], None, scale=[1])
    np.testing.assert_array_equal(res.match_of_reference, [0, 0, 1, 1])
    np.testing.assert_array_equal(res.bin_of_detailed, [0, 1])
    np.testing.assert_allclose(res.weights, [2.0, 2.0])


def test_two_measures_with_explicit_scale():
    # D = (0,0), (10,0), (0,10); R = (1,1), (9,1); scale (10, 10).
    # Reference 0 -> D0, reference 1 -> D1. D2 = (0,10) is unmatched: its
    # distance to D0 is sqrt(0 + 1) = 1, to D1 sqrt(1 + 1) -> D0, bin 0.
    # Bin 0: V = 1, N = 2 -> 0.5. Bin 1: V = 1, N = 1 -> 1.
    det = [[0, 0], [10, 0], [0, 10]]
    ref = [[1, 1], [9, 1]]
    res = reweight(det, ref, None, scale=[10, 10])
    np.testing.assert_allclose(res.weights, [0.5, 1.0, 0.5])
    np.testing.assert_array_equal(res.bin_of_detailed, [0, 1, 0])


def test_default_scale_is_reference_range_per_column():
    res = reweight([[0, 0], [1, 1]], [[0, 0], [2, 4]], None)
    np.testing.assert_allclose(res.scale, [2.0, 4.0])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_structural_properties_on_random_data(seed):
    rng = np.random.default_rng(seed)
    det = rng.normal(size=(300, 3))
    ref = rng.normal(0.3, 1.2, size=(120, 3))
    v = rng.uniform(0.5, 5.0, size=120)
    res = reweight(det, ref, reference_weights=v)
    assert res.weights.sum() == pytest.approx(v.sum(), rel=1e-12)
    assert np.all(res.weights > 0)
    assert res.n_bins == len(set(res.match_of_reference.tolist()))
    matched = np.zeros(300, dtype=bool)
    matched[res.match_of_reference] = True
    np.testing.assert_array_equal(res.matched, matched)
    # Unmatched records join the bin of a matched record.
    assert np.all(matched[res.bin_of_detailed[~matched]])
    assert 1.0 <= res.effective_sample_size <= 300.0


def test_identity_case_gives_unit_weights():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 3))
    res = reweight(x, x, None)
    np.testing.assert_allclose(res.weights, np.ones(80), rtol=0, atol=1e-15)
    np.testing.assert_array_equal(res.match_of_reference, np.arange(80))
    np.testing.assert_array_equal(res.match_distance, np.zeros(80))


def test_effective_sample_size_equal_weights():
    res = reweight(np.arange(10.0), np.arange(10.0), None)
    assert res.effective_sample_size == pytest.approx(10.0)


def test_result_is_frozen():
    res = reweight([0.0, 1.0], [0.0, 1.0], None)
    assert isinstance(res, ReweightResult)
    with pytest.raises(AttributeError):
        res.weights = np.zeros(2)  # type: ignore[misc]


@pytest.mark.parametrize("chunk_size", [1, 7, 100, 10**9])
def test_chunking_does_not_change_results(chunk_size, monkeypatch):
    rng = np.random.default_rng(7)
    # Rounded values make exact ties common, as in survey data.
    det = np.round(rng.normal(size=(150, 2)), 1)
    ref = np.round(rng.normal(size=(60, 2)), 1)
    v = rng.uniform(1, 3, size=60)
    base = reweight(det, ref, reference_weights=v)
    monkeypatch.setattr(core, "_CHUNK_SIZE", chunk_size)
    other = reweight(det, ref, reference_weights=v)
    np.testing.assert_array_equal(other.weights, base.weights)
    np.testing.assert_array_equal(other.bin_of_detailed, base.bin_of_detailed)
    np.testing.assert_array_equal(other.match_of_reference, base.match_of_reference)
    np.testing.assert_array_equal(other.match_distance, base.match_distance)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (dict(detailed=[[1, 2]], reference=[[1, 2, 3]]), "columns"),
        (
            dict(detailed=[[np.nan, 1]], reference=[[0, 1], [1, 2]]),
            "missing or infinite",
        ),
        (
            dict(detailed=[[0, 1]], reference=[[0, np.inf], [1, 2]]),
            "missing or infinite",
        ),
        (dict(detailed=np.empty((0, 2)), reference=[[0, 1], [1, 2]]), "at least one"),
        (dict(detailed=[[0, 1]], reference=np.empty((0, 2))), "at least one"),
        (dict(detailed=[0, 1], reference=[0, 1], reference_weights=[1, 0]), "positive"),
        (
            dict(detailed=[0, 1], reference=[0, 1], reference_weights=[1, -1]),
            "positive",
        ),
        (
            dict(detailed=[0, 1], reference=[0, 1], reference_weights=[1, np.nan]),
            "finite",
        ),
        (
            dict(detailed=[0, 1], reference=[0, 1], reference_weights=[1, 1, 1]),
            "one value per reference record",
        ),
        (dict(detailed=[0, 1], reference=[0, 1], scale=[0]), "positive"),
        (dict(detailed=[0, 1], reference=[0, 1], scale=[-1]), "positive"),
        (dict(detailed=[0, 1], reference=[0, 1], scale=[1, 1]), "one value per column"),
        (dict(detailed=[0, 1], reference=[5, 5]), "zero range"),
        (dict(detailed=[[0, 1]], reference=[[1, 2]]), "zero range"),
        (dict(detailed=np.zeros((2, 2, 2)), reference=[[0, 1]]), "1-D or 2-D"),
    ],
)
def test_validation_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        reweight(**{"reference_weights": None, **kwargs})


def test_single_reference_record_with_explicit_scale_is_allowed():
    res = reweight([0.0, 1.0, 2.0], [0.9], None, scale=[1.0])
    np.testing.assert_allclose(res.weights, [1 / 3] * 3)


def test_options_are_keyword_only():
    with pytest.raises(TypeError):
        reweight([0.0, 1.0], [0.0, 1.0], None, [1.0])


def test_error_gives_count_and_position():
    with pytest.raises(ValueError, match=r"2 record\(s\).*position 1"):
        reweight([0.0, np.nan, 2.0, np.inf], [0.0, 1.0], None)
    with pytest.raises(ValueError, match=r"1 value\(s\).*position 0"):
        reweight([0.0, 1.0], [0.0, 1.0], reference_weights=[0.0, 1.0])


def test_text_column_is_refused():
    pd = pytest.importorskip("pandas")
    det = pd.DataFrame({"stature": [170.0, 180.0], "sex": ["m", "m"]})
    with pytest.raises(ValueError, match="numeric columns.*missing values"):
        reweight(det, det, None)


def test_pandas_missing_values_are_refused():
    pd = pytest.importorskip("pandas")
    reference = pd.DataFrame({"stature": [170.0, 180.0], "mass": [70.0, pd.NA]})
    with pytest.raises(ValueError, match="missing values"):
        reweight(reference.astype("Float64"), reference.astype("Float64"), None)


def test_an_r_integer_na_is_read_as_missing():
    # reticulate passes an R integer NA as the smallest 32-bit integer
    na = np.iinfo(np.int32).min
    det = np.array([[170, 70], [na, 80]], dtype=np.int32)
    ref = np.array([[160, 60], [190, 100]], dtype=np.int32)
    with pytest.raises(ValueError, match=r"missing .* \(first at position 1\)"):
        reweight(det, ref, None)
    with pytest.raises(ValueError, match="missing or infinite"):
        reweight(ref, [[160, 60], [na, 100]], None)


def test_tables_with_different_column_labels_are_refused():
    pd = pytest.importorskip("pandas")
    det = pd.DataFrame({"stature": [170.0, 180.0], "mass": [70.0, 90.0]})
    ref = pd.DataFrame({"stature": [172.0, 178.0], "mass": [75.0, 85.0]})
    reweight(det, ref, None)  # same labels, same order: accepted
    with pytest.raises(ValueError, match="columns differ"):
        reweight(det, ref[["mass", "stature"]], None)


def test_mixed_units_warn():
    rng = np.random.default_rng(0)
    cm = rng.normal(175.0, 7.0, 200)
    with pytest.warns(UserWarning, match="same units"):
        reweight(cm * 10.0, cm, None)  # mm against cm


def test_poor_overlap_alone_does_not_warn():
    rng = np.random.default_rng(1)
    ref = rng.normal(175.0, 7.0, 500)
    det = rng.normal(190.0, 3.0, 50)  # tall subset; median inside the reference range
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reweight(det, ref, None)



def test_reference_weights_must_be_stated():
    with pytest.raises(TypeError, match="reference_weights"):
        reweight([0, 1], [0, 1])


def test_reference_weights_may_be_a_one_column_table():
    plain = reweight([0, 1, 2], [0, 2], [3, 4])
    table = reweight([0, 1, 2], [0, 2], [[3], [4]])
    np.testing.assert_array_equal(plain.weights, table.weights)


def test_a_single_number_is_one_record():
    assert reweight(1.0, [0.0, 2.0], None).weights.tolist() == [2.0]


def test_result_prints_a_summary():
    res = reweight([0, 10, 20, 30], [1, 29], [1000, 3000], scale=[10])
    assert repr(res) == (
        "ReweightResult\n"
        "  detailed records       4\n"
        "  reference records      2\n"
        "  sum of weights         4,000\n"
        "  bins                   2\n"
        "  effective sample size  3.2 (80% of 4)\n"
        "  match distance         median 0.100, 95th percentile 0.100, max 0.100"
    )


def test_unit_warning_names_the_column():
    pd = pytest.importorskip("pandas")
    cm = pd.DataFrame({"stature": [160.0, 170.0, 180.0], "bmi": [22.0, 25.0, 28.0]})
    with pytest.warns(UserWarning, match="^stature:"):
        reweight(cm.assign(stature=cm["stature"] * 10), cm, None)


def test_unreadable_value_is_shown():
    with pytest.raises(ValueError, match="82,5"):
        reweight([["82,5"], ["70"]], [60, 90], None)
