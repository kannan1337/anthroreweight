# Using anthroreweight from R

R users can call `anthroreweight` through [reticulate](https://cran.r-project.org/package=reticulate), which runs the Python package from an R session. The [user guide](guide.md) applies, with the differences below.

## Set up

Declare the package at the top of the script. With reticulate 1.41 or later, the first `import()` then builds a cached Python environment that contains it, which needs an internet connection once.

```r
library(reticulate)
py_require("anthroreweight")
arw <- import("anthroreweight")
```

If reticulate has already chosen a Python, for example through `RETICULATE_PYTHON` or an existing `r-reticulate` virtualenv, it ignores `py_require()`. Install the package in that Python with pip instead. To use an environment that already has the package, call `use_virtualenv("path/to/env")` or `use_condaenv()` before `import()` and leave out `py_require()`.

## Weight a sample

The example generates two data frames in place of your own files: `scans`, the detailed sample with sitting hip breadth, and `survey`, the reference data with a weight for each person.

```r
set.seed(2018)
people <- function(n, sex, mean_stature) {
  stature <- rnorm(n, mean_stature, 7)                  # cm
  mass <- 0.9 * stature - 75 + rnorm(n, 0, 12)          # kg
  data.frame(sex = sex, stature = stature, mass = mass,
             bmi = mass / (stature / 100)^2)
}
scans <- rbind(people(500, "male", 178), people(500, "female", 165))
scans$hip <- 210 + 2 * scans$mass + rnorm(1000, 0, 15)  # sitting, mm
survey <- rbind(people(3000, "male", 175), people(3000, "female", 162))
survey$survey_weight <- runif(6000, 500, 1500)
```

Convert the columns used for the weighting with `as.matrix()`. The columns of a matrix are matched by position only, so select them in both tables with the same `measures` vector.

```r
measures <- c("stature", "mass", "bmi")
weight_one_sex <- function(s) {
  detailed <- scans[scans$sex == s, ]
  reference <- survey[survey$sex == s, ]
  keep <- arw$trim_mask(as.matrix(detailed[measures]), as.matrix(reference[measures]),
                        tolerance = c(5, 5, 2))         # cm, kg, BMI
  detailed <- detailed[keep, ]
  result <- arw$reweight(as.matrix(detailed[measures]), as.matrix(reference[measures]),
                         reference[, "survey_weight"])
  print(result)
  detailed$sample_weight <- as.vector(result$weights)
  detailed
}
weighted <- rbind(weight_one_sex("male"), weight_one_sex("female"))
#> ReweightResult
#>   detailed records       500
#>   reference records      3000
#>   sum of weights         2,981,263
#>   bins                   480
#>   effective sample size  303.4 (61% of 500)
#>   match distance         median 0.014, 95th percentile 0.046, max 0.473
#> ReweightResult
#>   detailed records       500
#>   reference records      3000
#>   sum of weights         3,002,506
#>   bins                   480
#>   effective sample size  329.1 (66% of 500)
#>   match distance         median 0.013, 95th percentile 0.047, max 0.300
```

Take the weights with `[, "survey_weight"]` rather than `$survey_weight`. In R a misspelled `$` name gives `NULL`, which the package reads as a survey without weights; the bracket form stops with an error.

The guide explains how to [read the summary](guide.md#reading-the-summary). The same figures are fields of `result`, such as `result$effective_sample_size`.

## Use the weights

```r
men <- weighted[weighted$sex == "male", ]
arw$weighted_quantile(men$hip, c(0.05, 0.5, 0.95), men[, "sample_weight"])
#> [1] 321.0726 374.4835 425.8374
w <- weighted[, "sample_weight"]
sum(w[weighted$hip <= 420]) / sum(w)                  # share up to 420 mm
#> [1] 0.9552589
write.csv(weighted, "scans_weighted.csv", row.names = FALSE)
```

Prepare your own tables as the guide describes; `complete.cases()` finds the rows without missing values.

Where the guide passes `None`, pass `NULL`. Python counts from 0, so add 1 to positions, both in fields such as `result$match_of_reference` and in error messages. The help page of a function opens with `py_help(arw$reweight)`.

The package's warnings, such as the one for mixed units, are Python warnings. R's `tryCatch()` and `suppressWarnings()` do not see them, and an identical one is printed only once per session.

To cite the package, see [How to cite](https://github.com/kannan1337/anthroreweight#how-to-cite) in the README.
