"""Tests for the ANSUR II reader. Synthetic tables; real files only if provided."""

import os
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from anthroreweight.datasets import ansur2  # noqa: E402


def table(ids, sex, age, stature, mass_hg, id_col="subjectid", extra=None):
    """A minimal table in the public files' layout (mass in hectograms)."""
    n = len(ids)
    cols = {id_col: ids, "stature": stature, "weightkg": mass_hg}
    cols.update(extra or {"hipbreadthsitting": [400 + i for i in range(n)]})
    cols.update(
        {
            "Gender": sex,
            "Age": age,
            "Heightin": [70] * n,
            "Weightlbs": [180] * n,
            "Ethnicity": [None] * n,
        }
    )
    return pd.DataFrame(cols)


MEN = table(
    ids=[10001, 10002, 10003],
    sex=["Male"] * 3,
    age=[17, 30, 58],
    stature=[1776, 1702, 1735],
    mass_hg=[815, 726, 929],
)
WOMEN = table(
    ids=[20001, 20002],
    sex=["Female"] * 2,
    age=[26, 21],
    stature=[1560, 1665],
    mass_hg=[657, 534],
    id_col="SubjectId",
)


def test_mass_is_converted_to_kg_and_lengths_stay_in_mm():
    d = ansur2.select([MEN])
    assert d.measurements["weightkg"].tolist() == [81.5, 72.6, 92.9]
    assert d.measurements["stature"].tolist() == [1776, 1702, 1735]
    assert d.measurements["hipbreadthsitting"].tolist() == [400, 401, 402]


def test_input_frame_is_not_modified():
    before = MEN.copy()
    ansur2.select([MEN])
    pd.testing.assert_frame_equal(MEN, before)


def test_measures_match_nhanes_units():
    a = ansur2.select([MEN]).stature_mass_bmi()
    np.testing.assert_array_equal(a[:, 0], [177.6, 170.2, 173.5])
    np.testing.assert_array_equal(a[:, 1], [81.5, 72.6, 92.9])
    np.testing.assert_allclose(a[:, 2], a[:, 1] / (a[:, 0] / 100) ** 2, rtol=1e-15)
    assert a.shape == (3, 3)


def test_measurements_and_info_are_split():
    d = ansur2.select([MEN])
    assert list(d.measurements.columns) == ["stature", "weightkg", "hipbreadthsitting"]
    assert "Heightin" in d.info.columns and "Weightlbs" in d.info.columns
    assert list(d.info["subjectid"]) == [10001, 10002, 10003]


def test_both_files_combine_and_subject_column_is_normalised():
    assert "SubjectId" in WOMEN.columns
    d = ansur2.select([MEN, WOMEN])
    assert len(d) == 5
    assert d.sex.tolist() == [1, 1, 1, 2, 2]
    assert d.info["subjectid"].tolist()[-2:] == [20001, 20002]


def test_sex_and_inclusive_age_filters():
    d = ansur2.select([MEN, WOMEN], sex="male", age=(18, 58))
    assert d.info["subjectid"].tolist() == [10002, 10003]
    assert d.measurements.index.tolist() == [0, 1]
    d = ansur2.select([MEN, WOMEN], sex="female")
    assert d.info["subjectid"].tolist() == [20001, 20002]


def test_duplicate_subjects_are_rejected():
    with pytest.raises(ValueError, match="not unique"):
        ansur2.select([MEN, MEN])


def test_tables_with_different_columns_are_rejected():
    other = table([3], ["Male"], [30], [1700], [700], extra={"footlength": [270]})
    with pytest.raises(ValueError, match="columns differ"):
        ansur2.select([MEN, other])


def test_missing_and_non_numeric_measurements_are_rejected():
    gap = MEN.copy()
    gap.loc[1, "hipbreadthsitting"] = np.nan
    with pytest.raises(ValueError, match="missing values.*hipbreadthsitting"):
        ansur2.select([gap])
    text = MEN.copy()
    text["hipbreadthsitting"] = ["a", "b", "c"]
    with pytest.raises(ValueError, match="non-numeric.*hipbreadthsitting"):
        ansur2.select([text])


@pytest.mark.parametrize(
    "kwargs, message",
    [({"sex": "men"}, "sex"), ({"age": (58, 18)}, "age")],
)
def test_invalid_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ansur2.select([MEN], **kwargs)


def test_missing_required_column_is_reported():
    with pytest.raises(ValueError, match="weightkg"):
        ansur2.select([MEN.drop(columns="weightkg")])


def test_needs_a_table():
    with pytest.raises(ValueError, match="at least one"):
        ansur2.select([])


# Optional check on the real public files: set ANTHROREWEIGHT_ANSUR2_DIR to a
# folder holding ANSUR_II_MALE_Public.csv and ANSUR_II_FEMALE_Public.csv.
_REAL = os.environ.get("ANTHROREWEIGHT_ANSUR2_DIR")


@pytest.mark.skipif(not _REAL, reason="ANTHROREWEIGHT_ANSUR2_DIR not set")
def test_real_files():
    d = Path(_REAL)
    men = ansur2.load([d / "ANSUR_II_MALE_Public.csv"])
    both = ansur2.load(
        [d / "ANSUR_II_MALE_Public.csv", d / "ANSUR_II_FEMALE_Public.csv"]
    )
    assert len(men) == 4082 and len(both) == 4082 + 1986
    assert men.measurements.shape[1] == 93
    assert men.info.shape[1] == 15
    assert (both.sex == 2).sum() == 1986
    # The one non-ASCII character decodes (Windows-1252).
    assert men.info["Ethnicity"].dropna().str.contains("é").any()
    # Mass is now in kg: measured mass agrees with self-reported pounds.
    lbs = men.info["Weightlbs"].to_numpy(dtype=float)
    ratio = men.measurements["weightkg"].to_numpy()[lbs > 0] / (
        lbs[lbs > 0] * 0.45359237
    )
    assert abs(np.median(ratio) - 1) < 0.02
    a = men.stature_mass_bmi()
    assert np.all((a[:, 0] > 140) & (a[:, 0] < 210))  # stature, cm
    assert np.all((a[:, 1] > 35) & (a[:, 1] < 160))  # mass, kg


def test_one_file_may_be_given_as_a_path(tmp_path):
    path = tmp_path / "men.csv"
    MEN.to_csv(path, index=False)
    men = ansur2.load(path, age=(18, 58))
    assert repr(men) == "Ansur2: 2 records, 3 measurements"
    assert len(ansur2.load([str(path)])) == len(ansur2.load(str(path))) == 3
