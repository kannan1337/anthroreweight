# User guide

`anthroreweight` weights a *detailed* sample, which has many body measurements per person, to *reference* data, a survey of the target population with a weight for each person. The survey needs only a few measurements that the sample also has. Those used for the weighting are called the *common measures*. After weighting, the sample follows the survey on them, and every other measurement is used with the same weights. The method, and the terms *detailed* and *reference*, are those of Kumar and Parkinson (2018); the [method notes](method.md) give it step by step.

## Install

```bash
pip install "anthroreweight[data]"
```

This includes pandas, which the examples in this guide and the dataset readers use.

## Your own data

You need two tables with one row per person: the detailed sample, and a survey of the target population with a weight column. Both must have the common measures under the same column names and in the same units. Here both also have a `sex` column with the values `male` and `female`. Select the same age range in both first, and compute BMI if a table lacks it, as `mass_kg / (stature_cm / 100) ** 2`. Any measurements the two share can be used, as many as needed. The 2018 paper used stature, body mass and BMI, and later studies stature and BMI alone (Reddie and Parkinson 2022; Ackermann and Wischniewski 2023).

```python
import numpy as np
import pandas as pd
from anthroreweight import reweight, trim_mask, weighted_quantile

scans = pd.read_csv("scans.csv")    # the detailed sample
survey = pd.read_csv("survey.csv")  # the reference data
measures = ["stature_cm", "mass_kg", "bmi"]

scans = scans.dropna(subset=measures)
survey = survey.dropna(subset=measures + ["survey_weight"])
survey = survey[survey["survey_weight"] > 0]

parts = []
for sex in ["male", "female"]:
    detailed = scans[scans["sex"] == sex]
    reference = survey[survey["sex"] == sex]
    keep = trim_mask(detailed[measures], reference[measures], tolerance=[5, 5, 2])
    detailed = detailed[keep]
    survey_weights = reference["survey_weight"]
    result = reweight(detailed[measures], reference[measures], survey_weights)
    print(f"{sex}: {keep.sum()} of {keep.size} kept")
    print(result)
    parts.append(detailed.assign(sample_weight=result.weights))

weighted = pd.concat(parts)
weighted.to_csv("scans_weighted.csv", index=False)
```

Men and women are weighted separately, as in the 2018 paper. Trimming leaves out people with any common measure outside the survey's range by more than a tolerance, here the paper's 50 mm, 5 kg and 2 BMI units. Give it in the units of your tables (5 for 50 mm when stature is in cm).

`trim_mask` and `reweight` warn when the tables seem to be in different units, but they do not catch every case: mass in pounds against kilograms can pass, and nothing warns when men and women are weighted together.

`result.weights` has one weight per row of `detailed`, in the same order. The weights of each sex add up to that sex's total in the survey, so the two parts can be used together as one population. Keep a column that identifies each person in `scans`, so that the weights can be joined to other files later.

If the survey has no weights, pass `None` in their place.

### Percentiles and the share of people who fit

The other measurements may have missing values. For each calculation, leave out the people who lack a measurement it uses. A table of percentiles, one measurement at a time:

```python
table = {}
for name in ["stature_cm", "hip_breadth_mm", "popliteal_mm"]:
    rows = weighted.dropna(subset=[name])
    table[name] = weighted_quantile(rows[name], [0.05, 0.50, 0.95], rows["sample_weight"])
table = pd.DataFrame(table, index=["5th", "50th", "95th"]).T
print(table.round(1))
```

The share of people a design accommodates, here a seat for hip breadths up to 420 mm and popliteal heights from 380 mm:

```python
rows = weighted.dropna(subset=["hip_breadth_mm", "popliteal_mm"])
fits = (rows["hip_breadth_mm"] <= 420) & (rows["popliteal_mm"] >= 380)
print(rows["sample_weight"][fits].sum() / rows["sample_weight"].sum())
```

This counts the people who meet both limits, which separate percentiles do not give.

### A sample for tools that take no weights

Some digital human modelling tools accept only a list of people. Draw one, with each person's chance in proportion to the weight:

```python
drawn = weighted.sample(1000, replace=True, weights="sample_weight", random_state=1)
drawn.drop(columns="sample_weight").to_csv("population.csv", index=False)
```

People with large weights appear more than once. If the tool needs every measurement, drop the people with missing values from `weighted` first. Drawing adds random variation, so use the weights themselves where the tool allows it.

## Reading the summary

Printing a result shows a short summary, as in the README's example. The method finds the nearest detailed record for each person in the survey, and a bin forms around every record found this way (`result.n_bins`). The other records each join the bin of the nearest of these. The effective sample size (`result.effective_sample_size`, Kish 1992) is the number of equally weighted records that would carry about as much information as the weighted ones. The match distance (`result.match_distance`) is how far each person in the survey is from the nearest detailed record, in fractions of the survey's range, so 0.01 means at most 1% of the range on any common measure. A long upper tail means that part of the target population has no close counterpart in the sample.

There is no accepted cut-off for these figures. A small effective sample size means that a few records carry much of the weight; together with long distances it usually points to a mistake, or to a sample that lacks part of the population.

A direct check is the share of the target population that is heavier than anyone in the sample. After the loop above, `detailed`, `reference` and `survey_weights` hold the women:

```python
heavier = reference["mass_kg"] > detailed["mass_kg"].max()
print(survey_weights[heavier].sum() / survey_weights.sum())
```

If this is 0.05 or more, no weights can give the right 95th percentile of body mass, and measurements that go with mass, such as hip breadth, will tend to be too small in the upper tail.

`percentile_error` shows how closely the weighted sample follows the survey on a measurement both have, as in the worked example. It cannot check a measurement the survey lacks.

When reporting results, name the common measures and give the trimming tolerances, the number of records kept, the number of bins, the effective sample size and the package version.

## Worked example: NHANES to NHANES

The script [`examples/nhanes_worked_example.py`](examples/nhanes_worked_example.py) goes through the whole procedure in a case where the answer is known. A sample of 500 men from NHANES 2007–2010 plays the role of the detailed sample and is weighted to US men aged 18 to 65 in NHANES 2011–2014, the two groups of the sample-size study in the 2018 paper (§3.1). It prints the diagnostics and, with `percentile_error`, how far the percentiles are from the survey's before and after weighting. Waist circumference, which both samples have, is left out of the weighting, so the script also shows what happens to a measurement the weights were not built from.

It needs eight public files from the CDC in one folder, a demographics file (`DEMO`) and a body measures file (`BMX`) for each cycle:

| Cycle | Demographics | Body measures |
| --- | --- | --- |
| 2007–2008 | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/DEMO_E.xpt | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/BMX_E.xpt |
| 2009–2010 | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/DEMO_F.xpt | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/BMX_F.xpt |
| 2011–2012 | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/DEMO_G.xpt | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/BMX_G.xpt |
| 2013–2014 | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/DEMO_H.xpt | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/BMX_H.xpt |

NHANES use is governed by the [NCHS Data User Agreement](https://www.cdc.gov/nchs/policy/data-user-agreement.html): statistical analysis only, and no attempt to identify anyone.

```bash
python nhanes_worked_example.py FOLDER
```

In your own code, `load_body` also takes these web addresses in place of file names, so the files need not be downloaded by hand.

## ANSUR II as the detailed sample

ANSUR II is the 2012 Anthropometric Survey of US Army Personnel. Its public files hold 93 measurements for 4,082 men and 1,986 women and are distributed by the [Penn State OPEN Design Lab](https://www.openlab.psu.edu/ansur2/) (`ANSUR_II_MALE_Public.csv` and `ANSUR_II_FEMALE_Public.csv`). The [Defense Centers for Public Health – Aberdeen](https://ph.health.mil/topics/workplacehealth/ergo/Pages/Anthropometric-Database.aspx) describes the databases and states that they are cleared for unlimited public release. Cite the survey report: Gordon CC, Blackwell CL, Bradtmiller B, et al. (2014), *2012 Anthropometric Survey of U.S. Army Personnel: Methods and Summary Statistics*, NATICK/TR-15/007.

```python
from anthroreweight import reweight, trim_mask, weighted_quantile
from anthroreweight.datasets import ansur2, nhanes

army = ansur2.load(["ANSUR_II_MALE_Public.csv"], age=(18, 58))
us_men = nhanes.load_body(
    [("DEMO_G.xpt", "BMX_G.xpt"), ("DEMO_H.xpt", "BMX_H.xpt")],
    sex="male",
    age=(18, 58),
)

keep = trim_mask(army.stature_mass_bmi(), us_men.stature_mass_bmi(), tolerance=[5.0, 5.0, 2.0])
detailed = army.stature_mass_bmi()[keep]
result = reweight(detailed, us_men.stature_mass_bmi(), reference_weights=us_men.weight)

hip = army.measurements["hipbreadthsitting"].to_numpy()[keep]  # mm
print(weighted_quantile(hip, [0.05, 0.50, 0.95], result.weights))
```

The reader returns mass in kilograms, although the files give hectograms under the name `weightkg`; its help lists the other changes. ANSUR II describes the US Army of 2010–2012. The OPEN Design Lab notes that it is not an approximation of the US civilian population.

## When to use it

The method needs only the common measures and keeps every detailed record whole, so each person's measurements stay together. A measurement that is not used for the weighting is corrected only as far as it is related to those that are. Weights cannot add body sizes the detailed sample lacks, so the method does least well in the tails and wherever the detailed sample does not span the reference data (Parkinson and Reed 2026). The 2018 paper (§3.1) shows how the errors fall as the detailed sample grows from 100 to 2,000. For comparisons with other weighting methods, see Reddie and Parkinson (2022) and Ackermann and Wischniewski (2023). The [method notes](method.md#references) list the references.

## How to cite

See [How to cite](https://github.com/kannan1337/anthroreweight#how-to-cite) in the README.
