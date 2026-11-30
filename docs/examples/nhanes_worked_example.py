"""Worked example for the user guide (docs/guide.md).

A small detailed sample of 500 men from NHANES 2007-2010 is reweighted to
US men aged 18-65 in NHANES 2011-2014, using stature, mass and BMI. Waist
circumference is not used in the matching; the example checks how well the
weights carry it along, which is possible here because the reference data
measured it too.

Usage:

    python nhanes_worked_example.py FOLDER

FOLDER holds the eight public CDC files DEMO_E, BMX_E, DEMO_F, BMX_F (2007-2010)
and DEMO_G, BMX_G, DEMO_H, BMX_H (2011-2014), with the extension .xpt or .XPT.
Needs pandas (pip install "anthroreweight[data]"). The random seed is fixed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from anthroreweight import percentile_error, reweight, trim_mask, weighted_quantile
from anthroreweight.datasets.nhanes import load_body

SEED = 2018
N_DETAILED = 500
TOLERANCE = [5.0, 5.0, 2.0]  # cm, kg, BMI: the 2018 paper's 50 mm, 5 kg, 2
MEASURE_NAMES = ["stature (cm)", "mass (kg)", "BMI"]


def find(folder: Path, name: str) -> Path:
    """The file NAME.xpt or NAME.XPT in FOLDER."""
    for ext in (".xpt", ".XPT"):
        if (folder / f"{name}{ext}").exists():
            return folder / f"{name}{ext}"
    raise FileNotFoundError(f"{name}.xpt not found in {folder}")


def waist(folder: Path, cycles: str, seqn: np.ndarray) -> np.ndarray:
    """Waist circumference (cm, CDC variable BMXWAIST) in the order of SEQN."""
    bmx = pd.concat(
        [pd.read_sas(find(folder, f"BMX_{c}"), format="xport") for c in cycles]
    )
    return bmx.set_index("SEQN")["BMXWAIST"].reindex(seqn).to_numpy()


def main(folder: Path) -> None:
    pairs = {c: (find(folder, f"DEMO_{c}"), find(folder, f"BMX_{c}")) for c in "EFGH"}
    reference = load_body([pairs["G"], pairs["H"]], sex="male", age=(18, 65))
    pool = load_body([pairs["E"], pairs["F"]], sex="male", age=(18, 65))
    print(f"Reference: NHANES 2011-2014 men aged 18-65, {len(reference)} records")
    print(f"Pool:      NHANES 2007-2010 men aged 18-65, {len(pool)} records")

    # 500 men from the earlier cycles stand in for a detailed sample.
    rng = np.random.default_rng(SEED)
    rows = rng.choice(len(pool), size=N_DETAILED, replace=False)
    detailed = pool.stature_mass_bmi()[rows]

    # The published procedure: trim to the reference data's range, then reweight.
    keep = trim_mask(detailed, reference.stature_mass_bmi(), tolerance=TOLERANCE)
    detailed, rows = detailed[keep], rows[keep]
    result = reweight(detailed, reference.stature_mass_bmi(), reference.weight)
    print(f"\nDetailed records kept after trimming: {keep.sum()} of {keep.size}")
    print(f"Bins: {result.n_bins}")
    print(f"Effective sample size: {result.effective_sample_size:.0f}")
    q = np.quantile(result.match_distance, [0.5, 0.95, 1.0])
    print(f"Match distance, median / 95th percentile / max: {q.round(3).tolist()}")

    print("\nMean (max) absolute error over the 1st-99th percentiles")
    print(f"{'':16}{'equal weights':>18}{'reweighted':>18}")
    r, rw, w = reference.stature_mass_bmi(), reference.weight, result.weights
    for j, name in enumerate(MEASURE_NAMES):
        before = percentile_error(detailed[:, j], None, r[:, j], rw)
        after = percentile_error(detailed[:, j], w, r[:, j], rw)
        print(
            f"{name:16}{before.mean:>10.2f} ({before.max:5.2f})"
            f"{after.mean:>10.2f} ({after.max:5.2f})"
        )

    # A measurement the matching never saw: waist circumference.
    r_waist = waist(folder, "GH", reference.seqn)
    d_waist = waist(folder, "EF", pool.seqn[rows])
    rm, dm = ~np.isnan(r_waist), ~np.isnan(d_waist)
    before = percentile_error(d_waist[dm], None, r_waist[rm], reference.weight[rm])
    after = percentile_error(
        d_waist[dm], result.weights[dm], r_waist[rm], reference.weight[rm]
    )
    print(
        f"{'waist (cm)':16}{before.mean:>10.2f} ({before.max:5.2f})"
        f"{after.mean:>10.2f} ({after.max:5.2f})"
    )
    print(
        f"  (waist measured for {rm.sum()} of {rm.size} reference and "
        f"{dm.sum()} of {dm.size} detailed records)"
    )

    p = [0.05, 0.50, 0.95]
    rows_q = {
        "reference": weighted_quantile(r_waist[rm], p, reference.weight[rm]),
        "equal weights": weighted_quantile(d_waist[dm], p),
        "reweighted": weighted_quantile(d_waist[dm], p, result.weights[dm]),
    }
    print("\nWaist circumference (cm), 5th / 50th / 95th percentile")
    for label, values in rows_q.items():
        print(f"  {label:14}" + "".join(f"{v:>8.1f}" for v in values))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
