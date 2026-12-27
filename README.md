# anthroreweight

anthroreweight is a Python package that reweights a detailed anthropometric
sample to represent a target population. Such samples, for example body-scan or
military surveys, hold many measurements per person, but the people in them
often differ from those a product is designed for. The package gives each person
in the sample a weight, so that the weighted sample follows a survey of the
target population, the reference data, in the measurements the two share, such
as stature, body mass and BMI. The other measurements are then used with the
same weights, for example to find percentiles or the share of people a design
accommodates.

The method is the nearest-neighbour reweighting of Kumar and Parkinson (2018),
called 1-NN in later papers.

## Installation

```bash
pip install anthroreweight
```

It needs Python 3.10 or later and NumPy.

## Example

The people below are invented. The detailed sample includes sitting hip breadth.
The reference data, from a population 5 cm shorter on average, have only
stature, body mass, BMI and a survey weight.

```python
import numpy as np
from anthroreweight import reweight, trim_mask, weighted_quantile

rng = np.random.default_rng(2018)

def people(n, mean_stature):
    stature = rng.normal(mean_stature, 7, n)          # cm
    mass = 0.9 * stature - 75 + rng.normal(0, 12, n)  # kg
    bmi = mass / (stature / 100) ** 2
    return np.column_stack([stature, mass, bmi])

detailed = people(500, 178)
hip = 210 + 2 * detailed[:, 1] + rng.normal(0, 15, 500)  # sitting, mm
reference = people(3000, 173)
survey_weights = rng.uniform(500, 1500, 3000)

keep = trim_mask(detailed, reference, tolerance=[5, 5, 2])  # cm, kg, BMI
detailed, hip = detailed[keep], hip[keep]
result = reweight(detailed, reference, survey_weights)
print(result)
```

```text
ReweightResult
  detailed records       499
  reference records      3000
  sum of weights         2,990,389
  bins                   459
  effective sample size  235.6 (47% of 499)
  match distance         median 0.014, 95th percentile 0.061, max 0.333
```

`trim_mask` leaves out people more than 5 cm, 5 kg or 2 BMI units outside the
survey's range.
The guide explains [the summary](https://github.com/kannan1337/anthroreweight/blob/main/docs/guide.md#reading-the-summary).
The weights are then used with hip breadth:

```python
p = [0.05, 0.50, 0.95]
w = result.weights
print(weighted_quantile(hip, p).round())       # percentiles in the sample
print(weighted_quantile(hip, p, w).round())    # in the target population
print(round(w[hip <= 400].sum() / w.sum(), 2))  # share up to 400 mm
```

```text
[330. 379. 432.]
[323. 370. 421.]
0.83
```

The 95th percentile hip breadth is estimated at 421 mm in the target population,
against 432 mm in the sample.

## Documentation

- [User guide](https://github.com/kannan1337/anthroreweight/blob/main/docs/guide.md):
  start here for your own data. It goes from two tables to weights, percentiles
  and the share of people a design accommodates, and covers the readers for the
  public NHANES and ANSUR II files.
- [Using anthroreweight from R](https://github.com/kannan1337/anthroreweight/blob/main/docs/r.md).
- [Method notes](https://github.com/kannan1337/anthroreweight/blob/main/docs/method.md):
  the method step by step, with the choices made where the paper leaves a
  detail open.

## Questions and bug reports

Please use the [GitHub issues](https://github.com/kannan1337/anthroreweight/issues).

## How to cite

Please cite the method paper. The software is archived on Zenodo at
https://doi.org/10.5281/zenodo.25692720, which covers all versions. To cite the
version you used, take its own DOI from that page.

Kannan Anil Kumar and Matthew B. Parkinson (2018). Reweighting anthropometric
data using a nearest neighbour approach. *Ergonomics* 61(7), 923–932.
https://doi.org/10.1080/00140139.2017.1421265

```bibtex
@article{Kumar2018,
  author  = {Kumar, Kannan Anil and Parkinson, Matthew B.},
  title   = {Reweighting anthropometric data using a nearest neighbour approach},
  journal = {Ergonomics},
  volume  = {61},
  number  = {7},
  pages   = {923--932},
  year    = {2018},
  doi     = {10.1080/00140139.2017.1421265}
}
```

## Licence

MIT. See `LICENSE`.
