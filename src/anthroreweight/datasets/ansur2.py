"""Reader for the public ANSUR II files. Needs pandas.

The user guide describes the survey and where to get the files. The reader
changes three things in them:

- ``weightkg`` holds hectograms in the files and is divided by 10.
- The subject number, ``subjectid`` in one file and ``SubjectId`` in the
  other, becomes ``subjectid``.
- The text is read as Windows-1252, not UTF-8.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

ENCODING = "cp1252"

#: The 15 demographic and administrative columns of the public files.
INFO_COLUMNS = (
    "subjectid",
    "Gender",
    "Date",
    "Installation",
    "Component",
    "Branch",
    "PrimaryMOS",
    "SubjectsBirthLocation",
    "SubjectNumericRace",
    "Ethnicity",
    "DODRace",
    "Age",
    "Heightin",
    "Weightlbs",
    "WritingPreference",
)
_REQUIRED = ("subjectid", "Gender", "Age", "stature", "weightkg")
_SEX = {"male": "Male", "female": "Female"}
_SEX_CODE = {"Male": 1, "Female": 2}


@dataclass(frozen=True, eq=False, repr=False)
class Ansur2:
    """Selected ANSUR II records. Rows of both tables are aligned.

    Attributes
    ----------
    measurements : pandas.DataFrame
        The measured dimensions, columns named as in the public files. All in
        millimetres except ``weightkg``, which is in kilograms.
    info : pandas.DataFrame
        The demographic and administrative columns present in the files,
        including the self-reported ``Heightin`` and ``Weightlbs``.
    """

    measurements: pd.DataFrame
    info: pd.DataFrame

    def __repr__(self) -> str:
        return (
            f"Ansur2: {len(self)} records, {self.measurements.shape[1]} measurements"
        )

    @property
    def sex(self) -> NDArray[np.int64]:
        """1 male, 2 female (the NHANES coding, for use alongside it)."""
        return self.info["Gender"].map(_SEX_CODE).to_numpy(dtype=np.int64)

    def stature_mass_bmi(self) -> NDArray[np.float64]:
        """Stature (cm), mass (kg) and BMI (kg/m²) as an ``(n, 3)`` array.

        Same order and units as ``NhanesBody.stature_mass_bmi()``. BMI is not in
        the files; it is computed here from the measured stature and mass.
        """
        stature_cm = self.measurements["stature"].to_numpy(dtype=np.float64) / 10
        mass_kg = self.measurements["weightkg"].to_numpy(dtype=np.float64)
        bmi = mass_kg / (stature_cm / 100) ** 2
        return np.column_stack([stature_cm, mass_kg, bmi])

    def __len__(self) -> int:
        return len(self.measurements)


def select(
    frames: Sequence[pd.DataFrame],
    *,
    sex: Literal["male", "female"] | None = None,
    age: tuple[float, float] | None = None,
) -> Ansur2:
    """Combine, filter and convert ANSUR II tables already in memory.

    Parameters
    ----------
    frames : sequence of pandas DataFrames as read from the public files
        (mass still in hectograms), for example one for men and one for women.
    sex : keep only "male" or "female"; ``None`` keeps both.
    age : inclusive (low, high) age range in years; ``None`` keeps all ages.

    Raises
    ------
    ValueError
        On a missing required column, frames with different columns, a
        non-numeric or missing measurement, or invalid arguments.
    """
    import pandas as pd

    if len(frames) < 1:
        raise ValueError("at least one table is needed")
    if sex is not None and sex not in _SEX:
        raise ValueError("sex must be 'male', 'female' or None")
    if age is not None and not (len(age) == 2 and age[0] <= age[1]):
        raise ValueError("age must be an inclusive (low, high) pair with low <= high")

    tables = []
    for i, frame in enumerate(frames):
        ids = {c: "subjectid" for c in frame.columns if c.lower() == "subjectid"}
        f = frame.rename(columns=ids)
        missing = [c for c in _REQUIRED if c not in f.columns]
        if missing:
            raise ValueError(f"table {i}: missing columns {missing}")
        if tables and list(f.columns) != list(tables[0].columns):
            raise ValueError(f"table {i}: columns differ from table 0")
        tables.append(f)
    data = pd.concat(tables, ignore_index=True)

    if data["subjectid"].duplicated().any():
        raise ValueError("subject numbers are not unique across the tables")
    keep = np.ones(len(data), dtype=bool)
    if sex is not None:
        keep &= (data["Gender"] == _SEX[sex]).to_numpy()
    if age is not None:
        a = data["Age"].to_numpy(dtype=float)
        keep &= (a >= age[0]) & (a <= age[1])
    data = data[keep].reset_index(drop=True)

    info_cols = [c for c in data.columns if c in INFO_COLUMNS]
    meas_cols = [c for c in data.columns if c not in INFO_COLUMNS]
    meas = data[meas_cols]
    bad = [c for c in meas_cols if not pd.api.types.is_numeric_dtype(meas[c])]
    if bad:
        raise ValueError(f"non-numeric measurement columns: {bad}")
    gaps = [c for c in meas_cols if meas[c].isna().any()]
    if gaps:
        raise ValueError(f"missing values in measurement columns: {gaps}")
    meas = meas.copy()
    # Hectograms to kilograms. Division by 10 is correctly rounded.
    meas["weightkg"] = meas["weightkg"].to_numpy(dtype=np.float64) / 10
    return Ansur2(measurements=meas, info=data[info_cols].copy())


def load(
    paths: str | PathLike | Sequence[str | PathLike],
    *,
    sex: Literal["male", "female"] | None = None,
    age: tuple[float, float] | None = None,
) -> Ansur2:
    """Read the public ANSUR II CSV files and select records.

    Parameters
    ----------
    paths : one or both public files, e.g.
        ``["ANSUR_II_MALE_Public.csv", "ANSUR_II_FEMALE_Public.csv"]``.
    sex : keep only "male" or "female"; ``None`` keeps both.
    age : inclusive (low, high) age range in years; ``None`` keeps all ages.

    Examples
    --------
    Men aged 18 to 58 as a detailed sample, to be weighted on stature, mass
    and BMI::

        men = load(["ANSUR_II_MALE_Public.csv"], age=(18, 58))
        detailed = men.stature_mass_bmi()    # cm, kg, kg/m²
        hip = men.measurements["hipbreadthsitting"]  # carried along, mm
    """
    try:
        import pandas as pd
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError(
            'reading ANSUR II files needs pandas: pip install "anthroreweight[data]"'
        ) from err
    if isinstance(paths, (str, PathLike)):
        paths = [paths]
    frames = [pd.read_csv(p, encoding=ENCODING) for p in paths]
    return select(frames, sex=sex, age=age)
