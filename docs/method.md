# Method notes: nearest-neighbour reweighting

These notes give the method of Kumar and Parkinson (2018) as the package implements it. Where the paper leaves a detail open, the package's choice is stated at that point.

## 1. Purpose

A *detailed* sample has many body measurements per person but does not represent the population a product is designed for. The *reference* data represent that population through survey weights but have only a few measurements. Those that both have and that are used for the weighting are the *common measures*. *Detailed* and *reference* are the 2018 paper's terms (p. 925); the phrase *common measures* is taken from Reddie and Parkinson (2022, p. 1399). The method gives every detailed record a weight so that the weighted detailed sample follows the reference data on these measures, and every other measurement in the detailed sample is carried along by the same weights.

The package accepts any number of common measures. The 2018 paper allows any that the two samples share (pp. 925–926) and itself uses stature, body mass and BMI. BMI depends on the other two, and the paper includes it for that reason: with all three, the relationships among them in the reference data are more likely to carry over to the weighted sample (p. 925).

## 2. Inputs

| Symbol | Meaning |
| --- | --- |
| `D` | common measures of the detailed records, an `n_d × d` matrix without missing values |
| `R` | common measures of the reference records, an `n_r × d` matrix without missing values, in the same columns and units as `D` |
| `v` | reference survey weights, length `n_r`, all `> 0` (all 1 for a survey without weights) |
| `s` | scale per common measure, length `d`, all `> 0`. Default: the range of the reference data, `s_j = max_i R_ij − min_i R_ij`. The paper normalises by this range or by the range widened by a small margin (p. 926); the package uses the range itself |

## 3. Distance

`dist(a, b) = sqrt( Σ_j ((a_j − b_j) / s_j)² )`

When several candidates are at the same smallest distance, the one with the lowest index wins. Survey values are recorded to a fixed precision (NHANES stature and mass to 0.1), so exact ties occur in real data, and the result can then depend on the order of the records. Distances are compared as computed in double precision, so a change of units, such as millimetres for centimetres, can also change which of two tied records wins. Some single weights then differ, and percentiles hardly at all.

## 4. Algorithm

1. Match reference records. For each reference record `i`, `m(i)` is the index of the nearest detailed record. The matched records are `M = { m(i) }`.
2. Bins. Each matched detailed record `k ∈ M` seeds a bin: `b(k) = k`.
3. Attach the other records. Each detailed record `k ∉ M` joins the bin of its nearest matched detailed record `c(k) ∈ M`, ties to the lowest index: `b(k) = c(k)`. The paper bins these records in a second round "as if they were reference data", each assigned to its nearest neighbour (p. 926), without saying among which records; Reddie and Parkinson (2022, p. 1402) take the nearest among the records matched in step 1, as here, and Ackermann and Wischniewski (2023, p. 84) a record that already belongs to a cluster. A record attached in this step does not attract others.
4. Bin totals. For each bin `g ∈ M`: `V_g = Σ v_i` over reference records with `m(i) = g`, accumulated in reference order `i = 1..n_r`; `N_g =` number of detailed records with `b(k) = g`.
5. Weights. `w_k = V_{b(k)} / N_{b(k)}`.

Properties:
- `Σ_k w_k = Σ_i v_i`: the reference total is conserved.
- Every `w_k > 0`: no detailed record is discarded.
- If `D` and `R` are the same records with `v = 1`, and no two records are identical, every `w_k = 1`.

All pairs of records are compared; no approximate search is used.

### 4.1 Trimming the detailed sample

The 2018 paper (§2.1, pp. 925–926) first separates the data by sex. It then trims the detailed data to the bounds of the reference data, widened by a small margin because data in the extremes are sparse; the margin keeps more records in the tails. The paper used 50 mm, 5 kg and 2 BMI units. The package provides trimming as a separate function, applied before `reweight`, which does not trim:

- Keep detailed record `k` if, for every common measure `j`, `min_i R_ij − τ_j ≤ D_kj ≤ max_i R_ij + τ_j`. Bounds are inclusive.
- The tolerances `τ_j ≥ 0` are given in the units of the data. There is no default.
- Trimmed records are removed, not given weight zero. The kept records keep their original order, because ties go to the lowest position (§3).

## 5. Weighted quantiles

Quantiles use definition 5 of Hyndman and Fan (1996), the Hazen plotting position, extended to weights:

1. Drop records with zero weight. Sort values ascending with a stable sort; carry the weights along.
2. `W = Σ w`, `C_i =` cumulative weight up to and including sorted record `i`.
3. Plotting position `p_i = (C_i − w_i / 2) / W`.
4. `Q(p)` is the linear interpolation through the points `(0, x_(1)), (p_1, x_(1)), …, (p_n, x_(n)), (1, x_(n))`. Below `p_1` it returns the minimum and above `p_n` the maximum.

With equal weights this is the ordinary type-5 sample quantile, as in NumPy's `quantile(..., method="hazen")`.

## 6. Percentile errors

The 2018 paper compares the weighted detailed sample with the reference data at the 1st to 99th percentiles and reports the mean, standard deviation and maximum of the absolute differences (p. 927). It does not state the percentile definition or the divisor; the package uses §5 and `n − 1`. For one measurement present in both samples: `e_p = | Q_reference(p) − Q_detailed(p) |` for `p = 0.01, 0.02, …, 0.99`, where the reference quantile uses `v` and the detailed-sample quantile uses `w`.

## 7. Diagnostics

- Effective sample size: `n_eff = (Σ w)² / Σ w²`, which is `n / (1 + L)` in Kish (1992).
- Bins: the number of bins, which the 2018 paper also reports.
- Match distance: `dist(R_i, D_{m(i)})` for every reference record, which shows what share of the target population has no close detailed record.

## 8. Testing

The tests compare the package with a second, plain implementation of this description on generated cases, many with tied distances, and with examples worked by hand. The package's results have not been compared with those reported in the paper.

## References

- Ackermann A, Wischniewski S (2023). Comparing weighting algorithms for anthropometric datasets to enable the generation of representative digital human models. In *Advances in Digital Human Modeling (DHM 2023)*, Lecture Notes in Networks and Systems 744, 81–89. Springer. https://doi.org/10.1007/978-3-031-37848-5_9
- Hyndman RJ, Fan Y (1996). Sample quantiles in statistical packages. *The American Statistician* 50(4), 361–365. https://doi.org/10.1080/00031305.1996.10473566
- Kish L (1992). Weighting for unequal Pi. *Journal of Official Statistics* 8(2), 183–200.
- Kumar KA, Parkinson MB (2018). Reweighting anthropometric data using a nearest neighbour approach. *Ergonomics* 61(7), 923–932. https://doi.org/10.1080/00140139.2017.1421265
- Parkinson MB, Reed MP (2026). Generating a representative anthropometric dataset for U.S. children and youth. *Applied Ergonomics* 135, 104764. https://doi.org/10.1016/j.apergo.2026.104764
- Reddie M, Parkinson MB (2022). A comparison of approaches to reweighting anthropometric data. *Ergonomics* 65(10), 1397–1409. https://doi.org/10.1080/00140139.2022.2039409
