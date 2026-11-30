"""Tests for the NHANES reader. Synthetic frames; real files only if provided."""

import os
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from anthroreweight.datasets.nhanes import load_body, select_body  # noqa: E402


def frames(seqn, sex, age, wt, ht, mass, bmi):
    demo = pd.DataFrame(
        {"SEQN": seqn, "RIAGENDR": sex, "RIDAGEYR": age, "WTMEC2YR": wt}
    )
    bmx = pd.DataFrame({"SEQN": seqn, "BMXHT": ht, "BMXWT": mass, "BMXBMI": bmi})
    return demo, bmx


CYCLE_A = frames(
    seqn=[1, 2, 3, 4, 5],
    sex=[1, 2, 1, 1, 1],
    age=[17, 30, 18, 65, 66],
    wt=[100.0, 200.0, 300.0, 400.0, 500.0],
    ht=[170.0, 160.0, 175.0, np.nan, 180.0],
    mass=[70.0, 60.0, 80.0, 90.0, 85.0],
    bmi=[24.2, 23.4, 26.1, 27.0, 26.2],
)
CYCLE_B = frames(
    seqn=[11, 12, 13],
    sex=[1, 1, 2],
    age=[40, 50, 60],
    wt=[1000.0, 0.0, 3000.0],
    ht=[172.0, 168.0, 158.0],
    mass=[75.0, 72.0, 58.0],
    bmi=[25.4, 25.5, 23.2],
)


def test_single_cycle_filters_sex_and_inclusive_age():
    body = select_body([CYCLE_A], sex="male", age=(18, 65))
    # Records 3 and 4 are in range; 4 has a missing height and is dropped.
    assert body.seqn.tolist() == [3]
    assert body.n_dropped_missing == 1
    assert body.weight.tolist() == [300.0]
    np.testing.assert_array_equal(body.stature_mass_bmi(), [[175.0, 80.0, 26.1]])


def test_combined_cycles_divide_weights_and_drop_zero_weight():
    body = select_body([CYCLE_A, CYCLE_B], sex="male", age=(18, 65))
    assert body.seqn.tolist() == [3, 11]
    assert body.cycle.tolist() == [0, 1]
    assert body.weight.tolist() == [150.0, 500.0]  # each / 2 cycles
    assert body.n_dropped_missing == 2  # missing height, zero weight


def test_no_filters_keeps_all_complete_records():
    body = select_body([CYCLE_A])
    assert len(body) == 4
    assert sorted(body.sex.tolist()) == [1, 1, 1, 2]


def test_inner_join_on_seqn():
    demo, bmx = CYCLE_A
    body = select_body([(demo, bmx[bmx.SEQN != 3])], sex="male", age=(18, 65))
    assert len(body) == 0


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"sex": "men"}, "sex"),
        ({"age": (65, 18)}, "age"),
    ],
)
def test_invalid_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        select_body([CYCLE_A], **kwargs)


def test_missing_column_is_reported():
    demo, bmx = CYCLE_A
    with pytest.raises(ValueError, match="WTMEC2YR"):
        select_body([(demo.drop(columns="WTMEC2YR"), bmx)])


def test_files_from_different_cycles_are_reported():
    with pytest.raises(ValueError, match="same cycle"):
        select_body([(CYCLE_A[0], CYCLE_B[1])])


def test_the_same_cycle_twice_is_reported():
    with pytest.raises(ValueError, match="twice"):
        select_body([CYCLE_A, CYCLE_A])


def test_a_single_pair_of_files_is_one_cycle(monkeypatch):
    files = {"DEMO_A.xpt": CYCLE_A[0], "BMX_A.xpt": CYCLE_A[1]}
    monkeypatch.setattr(pd, "read_sas", lambda path, format: files[path])
    one = load_body(("DEMO_A.xpt", "BMX_A.xpt"))
    assert one.seqn.tolist() == load_body([("DEMO_A.xpt", "BMX_A.xpt")]).seqn.tolist()
    assert repr(one).startswith("NhanesBody: 4 records (1 dropped")


def test_needs_a_cycle():
    with pytest.raises(ValueError, match="at least one"):
        select_body([])


# Optional check on the real CDC files: set ANTHROREWEIGHT_NHANES_DIR to a
# folder holding DEMO_G and BMX_G (.xpt as the CDC serves them, or .XPT).
_REAL = os.environ.get("ANTHROREWEIGHT_NHANES_DIR")


@pytest.mark.skipif(not _REAL, reason="ANTHROREWEIGHT_NHANES_DIR not set")
def test_real_files_2011_12_adult_men():
    d = Path(_REAL)
    def find(name):
        for ext in (".xpt", ".XPT"):
            if (d / f"{name}{ext}").exists():
                return d / f"{name}{ext}"
        raise FileNotFoundError(name)

    body = load_body([(find("DEMO_G"), find("BMX_G"))], sex="male", age=(18, 65))
    assert len(body) > 1000
    assert np.all(body.weight > 0)
    assert np.all((body.stature > 100) & (body.stature < 230))
    assert np.allclose(body.bmi, body.mass / (body.stature / 100) ** 2, atol=0.1)
