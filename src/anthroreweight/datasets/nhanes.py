"""NHANES body measures: stature, body mass and BMI with exam weights.

Reads the public CDC files for one or more two-year survey cycles: the
demographics file (``DEMO_*.xpt``) and the body measures file
(``BMX_*.xpt``), from https://wwwn.cdc.gov/nchs/nhanes/. Needs pandas
(``pip install "anthroreweight[data]"``).

Variables used (CDC names): ``SEQN`` respondent number, ``RIAGENDR`` sex
(1 male, 2 female), ``RIDAGEYR`` age in years at screening, ``WTMEC2YR``
two-year examination weight, ``BMXHT`` standing height (cm), ``BMXWT`` weight
(kg), ``BMXBMI`` body mass index (kg/m²).

Weights: when several two-year cycles are combined, each exam weight is
divided by the number of cycles, following the NHANES weighting tutorial
(https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx). That rule holds
for two-year cycles from 2001-2002 onward. It does not cover combinations
that include 1999-2000 (NCHS supplies four-year weights for 1999-2002) or the
2017-March 2020 pre-pandemic files (a 3.2-year cycle with its own weight);
this reader does not handle those. Records without stature, mass or BMI, or with a zero
exam weight are dropped, and their number is kept in ``n_dropped_missing``.

Use of NHANES public-use data is governed by the NCHS Data User Agreement
(https://www.cdc.gov/nchs/policy/data-user-agreement.html).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from typing import Literal

import numpy as np
from numpy.typing import NDArray

MEASURES = ("BMXHT", "BMXWT", "BMXBMI")
_DEMO_COLS = ("SEQN", "RIAGENDR", "RIDAGEYR", "WTMEC2YR")
_SEX_CODE = {"male": 1, "female": 2}


@dataclass(frozen=True, eq=False, repr=False)
class NhanesBody:
    """Selected NHANES records. Arrays are aligned, one entry per record.

    Attributes
    ----------
    seqn : respondent sequence numbers.
    cycle : index of the input cycle each record came from (0-based).
    sex : 1 male, 2 female (CDC coding).
    age : age in years at screening (top-coded by CDC: at 80 from 2007-2008,
        at 85 in earlier cycles).
    stature, mass, bmi : standing height (cm), body mass (kg), BMI (kg/m²).
    weight : exam weight, divided by the number of cycles combined.
    n_dropped_missing : records in the age and sex selection dropped for
        missing stature, mass or BMI or a zero exam weight.
    """

    seqn: NDArray[np.int64]
    cycle: NDArray[np.int64]
    sex: NDArray[np.int64]
    age: NDArray[np.float64]
    stature: NDArray[np.float64]
    mass: NDArray[np.float64]
    bmi: NDArray[np.float64]
    weight: NDArray[np.float64]
    n_dropped_missing: int

    def __repr__(self) -> str:
        return (
            f"NhanesBody: {len(self)} records ({self.n_dropped_missing} dropped "
            "for missing stature, mass or BMI or a zero exam weight)"
        )

    def stature_mass_bmi(self) -> NDArray[np.float64]:
        """Stature (cm), mass (kg) and BMI (kg/m²) as an ``(n, 3)`` array."""
        return np.column_stack([self.stature, self.mass, self.bmi])

    def __len__(self) -> int:
        return int(self.seqn.size)


def select_body(
    cycles: Sequence[tuple[object, object]],
    *,
    sex: Literal["male", "female"] | None = None,
    age: tuple[float, float] | None = None,
) -> NhanesBody:
    """Merge, filter and weight NHANES frames already in memory.

    Parameters
    ----------
    cycles : sequence of (demo, bmx) pandas DataFrames, one pair per cycle.
    sex : keep only "male" or "female"; ``None`` keeps both.
    age : inclusive (low, high) age range in years; ``None`` keeps all ages.
    """
    if len(cycles) < 1:
        raise ValueError("at least one cycle is needed")
    if sex is not None and sex not in _SEX_CODE:
        raise ValueError("sex must be 'male', 'female' or None")
    if age is not None and not (len(age) == 2 and age[0] <= age[1]):
        raise ValueError("age must be an inclusive (low, high) pair with low <= high")
    n_cycles = len(cycles)
    parts = []
    dropped = 0
    for i, (demo, bmx) in enumerate(cycles):
        missing = [c for c in _DEMO_COLS if c not in demo.columns]
        missing += [c for c in ("SEQN", *MEASURES) if c not in bmx.columns]
        if missing:
            raise ValueError(
                f"cycle {i}: missing columns {missing}; give each cycle as (DEMO, BMX)"
            )
        merged = demo[list(_DEMO_COLS)].merge(
            bmx[["SEQN", *MEASURES]], on="SEQN", how="inner", validate="one_to_one"
        )
        if merged.empty:
            raise ValueError(
                f"cycle {i}: the DEMO and BMX tables have no respondent in common; "
                "check that both are from the same cycle"
            )
        keep = np.ones(len(merged), dtype=bool)
        if sex is not None:
            keep &= (merged["RIAGENDR"] == _SEX_CODE[sex]).to_numpy()
        if age is not None:
            a = merged["RIDAGEYR"].to_numpy(dtype=float)
            keep &= (a >= age[0]) & (a <= age[1])
        sel = merged[keep]
        complete = sel[list(MEASURES)].notna().all(axis=1).to_numpy() & (
            sel["WTMEC2YR"].fillna(0).to_numpy(dtype=float) > 0
        )
        dropped += int((~complete).sum())
        sel = sel[complete]
        parts.append((i, sel))

    def cat(col: str, dtype: type) -> NDArray:
        return np.concatenate([p[col].to_numpy(dtype=dtype) for _, p in parts])

    seqn = cat("SEQN", np.int64)
    if np.unique(seqn).size < seqn.size:
        raise ValueError("a respondent appears twice: is the same cycle given twice?")
    return NhanesBody(
        seqn=seqn,
        cycle=np.concatenate([np.full(len(p), i, dtype=np.int64) for i, p in parts]),
        sex=cat("RIAGENDR", np.int64),
        age=cat("RIDAGEYR", np.float64),
        stature=cat("BMXHT", np.float64),
        mass=cat("BMXWT", np.float64),
        bmi=cat("BMXBMI", np.float64),
        weight=cat("WTMEC2YR", np.float64) / n_cycles,
        n_dropped_missing=dropped,
    )


def load_body(
    cycles: Sequence[tuple[str | PathLike, str | PathLike]],
    *,
    sex: Literal["male", "female"] | None = None,
    age: tuple[float, float] | None = None,
) -> NhanesBody:
    """Read NHANES DEMO and BMX transport files and select records.

    Parameters
    ----------
    cycles : sequence of (demo_path, bmx_path), one pair per two-year cycle,
        e.g. ``[("DEMO_G.xpt", "BMX_G.xpt"), ("DEMO_H.xpt", "BMX_H.xpt")]``.
        A single pair is read as one cycle.
    sex : keep only "male" or "female"; ``None`` keeps both.
    age : inclusive (low, high) age range in years; ``None`` keeps all ages.

    Returns
    -------
    NhanesBody
        ``stature_mass_bmi()`` gives the three as an ``(n, 3)`` array for
        ``reweight``, ``weight`` the survey weights and ``seqn`` the
        respondent numbers.

    Notes
    -----
    Pregnant women are not excluded. To drop them, read ``RIDEXPRG``
    (pregnancy status, released for women aged 20 to 44) from the DEMO files
    and remove their ``seqn``.

    Examples
    --------
    US men aged 18 to 65, NHANES 2011-2014, with their weights::

        men = load_body([("DEMO_G.xpt", "BMX_G.xpt"), ("DEMO_H.xpt", "BMX_H.xpt")],
                        sex="male", age=(18, 65))
        reference, survey_weights = men.stature_mass_bmi(), men.weight
    """
    try:
        import pandas as pd
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError(
            'reading NHANES files needs pandas: pip install "anthroreweight[data]"'
        ) from err
    if len(cycles) == 2 and all(isinstance(c, (str, PathLike)) for c in cycles):
        cycles = [cycles]
    frames = [
        (pd.read_sas(demo, format="xport"), pd.read_sas(bmx, format="xport"))
        for demo, bmx in cycles
    ]
    return select_body(frames, sex=sex, age=age)
