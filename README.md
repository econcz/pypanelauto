# pypanelauto — Automatic ARIMA and Exponential Smoothing in Time Series and Panels

**pypanelauto** brings the automatic time-series estimators of the R package [forecast](https://cran.r-project.org/package=forecast) to Python and applies them to every series of a multidimensional panel. `auto_arima()` is the Hyndman–Khandakar (2008) algorithm of `auto.arima()`, and `ets()` selects the best exponential smoothing state space model ETS(E,T,S) of Hyndman et al. (2002, 2008), as `ets()` does. Both are ported line by line from R, together with the routines they rest on: R's `stats::arima()` (the Kalman-filter likelihood of Gardner, Harvey and Phillips, 1980, and the conditional sum of squares), the BFGS and Nelder–Mead minimizers of R's `optim()`, the KPSS test and the STL decomposition. The selected models, criteria and forecasts are therefore those of R, not merely similar ones (see [Correspondence with R and Stata](#correspondence-with-r-and-stata)). `panelauto()` estimates every series of a panel and collects one table of the selected models, the dispersion of their orders or components across the panels, and forecasts or backcasts of all series. All calculations use numpy.float64 precision.

**Version of the R package forecast.** Version 1.2.0 corresponds to `auto.arima()` and `ets()` of forecast 9.1.0 (CRAN, December 10, 2026); version 1.1.0 corresponded to forecast 9.0.x. It also corresponds to [rpanelauto](https://github.com/econcz/rpanelauto) used with it, to the Julia package [PanelAuto.jl](https://github.com/econcz/PanelAuto.jl), and to the Stata commands `arimaauto` (option `r`), `etsauto`, [`xtarimau`](https://github.com/econcz/stata-xtarimau) and [`xtetsu`](https://github.com/econcz/stata-xtetsu). To reverse time series and estimate models on the reversed data, see [pypanelrev](https://github.com/econcz/pypanelrev) (R: [rpanelrev](https://github.com/econcz/rpanelrev), Julia: [PanelRev.jl](https://github.com/econcz/PanelRev.jl), Stata: [`xtrevu`](https://github.com/econcz/stata-xtrevu)). Changes between versions are listed in [CHANGELOG.md](https://github.com/econcz/pypanelauto/blob/main/CHANGELOG.md).

## Contents

- [Installation](#installation)
- [How pypanelauto Works](#how-pypanelauto-works): [In Plain Terms](#in-plain-terms), [Notation](#notation), [Choosing the Differences](#choosing-the-differences), [Fitting One Model](#fitting-one-model), [Information Criteria](#information-criteria-and-rejected-models), [The Stepwise Search](#the-stepwise-search), [Exponential Smoothing](#exponential-smoothing), [Forecasts](#forecasts), [Panels](#panels-panelauto)
- [Examples](#examples):
  [1. Quick Example](#1-quick-example-auto_arima),
  [2. Forecasts](#2-forecasts-forecast_arima),
  [3. Exponential Smoothing](#3-exponential-smoothing-ets-and-forecast_ets),
  [4. Bulk Search](#4-bulk-search-stepwisefalse),
  [5. Fixed Orders](#5-fixed-orders-arima),
  [6. Differencing Tests](#6-differencing-tests),
  [7. Tracing the Search](#7-tracing-the-search-tracetrue),
  [8. A Panel of ARIMA Models](#8-a-panel-of-arima-models-panelauto),
  [9. A Panel of ETS Models](#9-a-panel-of-ets-models),
  [10. Backcasting](#10-backcasting-reversetrue),
  [11. Failing Series](#11-failing-series-on_error),
  [12. Pre- and Post-Estimation](#12-pre--and-post-estimation),
  [13. Regression with ARIMA Errors](#13-regression-with-arima-errors-xreg),
  [14. Gaps](#14-gaps-in-the-time-dimension-gaps),
  [15. Summaries Only](#15-summaries-only-keep_modelsfalse),
  [16. Fitted Values and All ETS Models](#16-fitted-values-residuals-and-all-ets-models),
  [17. The Examples of Stata's xtarimau and xtetsu](#17-the-examples-of-statas-xtarimau-and-xtetsu)
- [User Reference](#user-reference): [`auto_arima()`](#automatic-arima-auto_arima), [`arima()`](#fixed-orders-arima), [forecasts](#forecasts-forecast_arima-and-forecast_ets), [`ets()`](#exponential-smoothing-ets), [tests](#differencing-tests), [`panelauto()`](#panels-panelauto-1), [results](#results-of-panelauto), [`optim()`](#rs-optim-optim)
- [Warnings and Troubleshooting](#warnings-and-troubleshooting)
- [Correspondence with R and Stata](#correspondence-with-r-and-stata)
- [Limitations](#limitations)
- [What's New in 1.2.0](#whats-new-in-120)
- [Citing](#citing)
- [Acknowledgments](#acknowledgments) · [Bibliography](#bibliography) · [License](#license)

## Installation

```bash
pip install pypanelauto
```

or, from the conda channel `ilyabolotov`,

```bash
conda install -c ilyabolotov -c conda-forge pypanelauto
```

The package requires Python ≥ 3.11, NumPy, SciPy, pandas and Numba (the Kalman filter, the initial covariance and the STL smoother are compiled; the first call of a session therefore takes a few seconds longer).

## How pypanelauto Works

### In Plain Terms

A seasonal ARIMA model describes a time series by how many times it has to be differenced to become stationary (d regular and D seasonal differences), how the differenced series depends on its own past values (the autoregressive orders p and P) and on past shocks (the moving-average orders q and Q), and whether it has a mean or a drift. An exponential smoothing (ETS) model describes it instead by a level, a trend and a season that are updated by every new observation, with additive or multiplicative errors. Both families contain many candidate models, and choosing among them by hand is slow and subjective.

The automatic procedures of the R package forecast choose a model by rules that have been tested on thousands of series: `auto.arima()` first decides the differencing by statistical tests and then searches the orders by an information criterion, `ets()` fits every admissible exponential smoothing model and keeps the best one. pypanelauto ports both, and `panelauto()` applies either (or any other estimator) to every series of a panel: every country, firm or product gets its own model, and the results are gathered in one table.

### Notation

| Symbol | Meaning | In the package |
|---|---|---|
| y_t, n | the series and its number of non-missing observations | `y`, `fit.nobs` (after differencing) |
| m | seasonal period (12 monthly, 4 quarterly, 1 non-seasonal) | `m`, `fit.arma[4]` |
| p, d, q | non-seasonal AR order, differences, MA order | `fit.arma[0]`, `fit.arma[5]`, `fit.arma[1]` |
| P, D, Q | seasonal AR order, differences, MA order | `fit.arma[2]`, `fit.arma[6]`, `fit.arma[3]` |
| φ(B), θ(B), Φ(Bᵐ), Θ(Bᵐ) | AR and MA polynomials of the backshift operator B | `fit.coef` (`ar1…`, `ma1…`, `sar1…`, `sma1…`) |
| c, δ | mean (d + D = 0) or drift (d + D = 1) | coefficient `intercept` or `drift` |
| σ² | innovation variance | `fit.sigma2` |
| L | log-likelihood | `fit.loglik` |
| k | number of estimated parameters plus one (σ²) | `npar` in the formulas below |
| α, β, γ, φ | ETS smoothing parameters of level, trend, season and damping | `fit.alpha`, `fit.beta`, `fit.gamma`, `fit.phi` |
| ℓ_t, b_t, s_t | ETS level, trend and seasonal states | `fit.states` |

The model is φ(B) Φ(Bᵐ) (1 − B)ᵈ (1 − Bᵐ)ᴰ (y_t − c − δt − x_tᵀβ) = θ(B) Θ(Bᵐ) ε_t with ε_t ~ N(0, σ²).

### Choosing the Differences

**Seasonal differences (D).** `nsdiffs(test = "seas")`: if n > 2m, the series is decomposed by STL (`mstl()` = `stl(s.window = 11)`, two inner loess iterations, Cleveland et al., 1990) into trend, season S and remainder R, and one seasonal difference is taken if the seasonal strength max(0, min(1, 1 − var(R) / var(R + S))) exceeds 0.64. The STL smoother is a port of R's `stl.f` (`stless`, `stlest`, `stlss`, `stlma`). With regressors, the test is run on the residuals of the regression of y on them.

**Regular differences (d).** `ndiffs(test = "kpss")`: the KPSS statistic of the level-stationarity test with the lag truncation trunc(3√n / 13) (`urca::ur.kpss(type = "mu")`) is compared with the critical values 0.347, 0.463, 0.574 and 0.739; its p-value is interpolated in (0.10, 0.05, 0.025, 0.01). While p < 0.05 and d < 2, the series is differenced once more. The test runs on the seasonally differenced series. A constant series needs no difference.

### Fitting One Model

Every model is fitted as R's `stats::arima()` does, by **CSS-ML**:

1. **Conditional sum of squares.** The parameters minimizing ½ log(Σ e_t² / n_used) over t > n_cond (n_cond = p + mP + d + mD) are found by R's BFGS minimizer `vmmin` (at most 100 iterations, relative tolerance √ε, numerical gradients with steps 10⁻³, parameters scaled by `parscale`, i.e. 1 for ARMA terms and 10 standard errors of the initial regression for the regression terms).
2. **Exact maximum likelihood.** Starting from the CSS estimates (rejected if their AR part is non-stationary), the Gaussian likelihood is computed by the Kalman filter of Gardner, Harvey and Phillips (1980) (`ARIMA_Like`; initial state covariance of the stationary part by `getQ0`, diffuse prior κ = 10⁶ for the differenced states) and maximized by BFGS over the transformed AR parameters (Jones, 1980: tanh and the Durbin–Levinson recursion, so that the AR part stays stationary). MA polynomials with roots inside the unit circle are inverted (`maInvert`).
3. **Coefficient covariance.** The numerical Hessian of `optimhess()` gives var(β̂) = A (H · n_used)⁻¹ Aᵀ with the Jacobian A of the AR transformation; a singular Hessian (reciprocal condition number below ε) makes the fit fail, as `solve()` does in R.

A mean (d + D = 0) is an intercept, a drift (d + D = 1) a regression on t = 1, …, n; with other regressors, the model is a regression with ARIMA errors whose regressors are differenced together with y.

### Information Criteria and Rejected Models

With k = number of estimated coefficients + 1 and n* = n − d − mD:

| Criterion | Formula |
|---|---|
| AIC | −2L + 2k |
| AICc | AIC + 2k(k + 1) / (n* − k − 1) |
| BIC | AIC + k (log n* − 2) |

With `approximation=True` (default for n > 150 or m > 12), the search uses the CSS fits with AIC = offset + n* log σ²_CSS + 2k, where the offset −2L − n log σ² comes from the ML fit of the model without ARMA terms. A model is **rejected** (criterion = Inf) if its fit fails, if its AR or MA polynomial has a root of modulus below 1.01, or if a coefficient variance is not positive (`checkarima()`). After a fit is accepted, σ² is replaced by the unbiased Σe² / (n* − k + 1), which is used by the forecasts.

### The Stepwise Search

| Step | Models |
|---|---|
| start | ARIMA(2,d,2)(1,D,1), (0,d,0)(0,D,0), (1,d,0)(1,D,0), (0,d,1)(0,D,1) with the constant of d + D, and (0,d,0)(0,D,0) without it; if the last one is the best, the search goes on without the constant (for n < 10: at most order 1, no seasonal terms) |
| neighbors, in this order | P − 1, Q − 1, P + 1, Q + 1, (P − 1, Q − 1), (P − 1, Q + 1), (P + 1, Q − 1), (P + 1, Q + 1), p − 1, q − 1, p + 1, q + 1, (p − 1, q − 1), (p − 1, q + 1), (p + 1, q − 1), (p + 1, q + 1) |
| move | to the first neighbor that improves the criterion; then start again from it |
| constant | if no neighbor improves, the model with the constant switched (if allowed) |
| stop | when no model improves or 94 models (`nmodels`) have been fitted |
| limits | p, q ≤ 5 and ≤ n/3; P, Q ≤ 2 and ≤ n/(3m); p, q < m in seasonal models |

Models fitted before are not fitted again. With `stepwise=False`, all models with p + q + P + Q ≤ 5 (`max_order`) are fitted, with and without the constant. With the approximation, the models are refitted by ML in the order of their approximate criteria until one is accepted.

### Exponential Smoothing

| Component | Additive | Multiplicative |
|---|---|---|
| error | y_t = μ_t + ε_t | y_t = μ_t (1 + ε_t) |
| trend N, A, Ad, M, Md | ℓ_{t−1}, ℓ_{t−1} + b_{t−1}, ℓ_{t−1} + φb_{t−1} | ℓ_{t−1} b_{t−1}, ℓ_{t−1} b_{t−1}^φ |
| season | μ_t + s_{t−m} | μ_t · s_{t−m} |

The states are updated by α, β, γ and damped by φ (Hyndman et al., 2008, Table 2.1; `etscalc()`). The **model space** has the errors A and M, the trends N, A, Ad (and M, Md with `allow_multiplicative_trend=True`), the seasons N, A, M, except the models with infinite forecast variance (A error with M trend or season; M error with M trend and A season) unless `restrict=False`; multiplicative components require positive data, seasonal models 2 ≤ m ≤ 24 and n > m. **Initial states** come from `initstate()`: a classical decomposition by centered moving averages (for fewer than three seasons, a regression on a trend and one pair of Fourier terms) and a regression on the first max(10, 2m) seasonally adjusted values. The **likelihood** n log Σε_t² (+ 2 Σ log|μ_t| for multiplicative errors) is minimized over the parameters and the initial states by R's Nelder–Mead `nmmin` (at most 2,000 evaluations) inside the usual bounds (`lower`, `upper`, β < α, γ < 1 − α) and/or the admissible region of the state space model (`bounds`). AIC = L* + 2k, AICc and BIC as above with k = number of parameters and initial states plus one; σ² = Σε² / (n − k + 1).

### Forecasts

**ARIMA** (`forecast_arima()`): the Kalman filter is run forward from the last state (`KalmanForecast()`); the forecast variance is the filter's variance times σ², and the intervals are ŷ ± z_{(1+level)/2} · se. Regression terms (mean, drift, `xreg`) are added; future values of `xreg` must be supplied. **ETS** (`forecast_ets()`): point forecasts from the last state and analytical variances of the model classes 1–3 of Hyndman et al. (2008) (`class1()`, `class2()`, `class3()`); models with a multiplicative trend have point forecasts only.

### Panels: `panelauto()`

`panelauto(data, vars, dimensions, estimate)` takes a data frame in long format; the last of `dimensions` is the time dimension, the others define the panels. For every group and variable:

1. the observations are ordered by time and their spacing is checked: the step is `time_step` or the smallest difference; unequally spaced values warn and are treated as equally spaced (`gaps="warn"`), stop (`"stop"`) or are filled with NaN in the missing periods (`"fill"`);
2. with `reverse=True`, the series is reversed (its forecasts are backcasts);
3. `preestimation(data)` transforms the data of the group;
4. `estimate(series, **kwargs)` is called (by default `auto_arima`; if `estimate` has a parameter `m`, the `frequency` is passed to it); a failure stops (`on_error="stop"`), is kept with its message (`"warn"`) or is skipped (`"skip"`);
5. `postestimation(data, model[, variable])` may add variables (e.g. fitted values), which are collected in the result.

`as_data_frame()`, `panelauto_heterogeneity()` and `panelauto_forecast()` read the result.

## Examples

The examples use the R datasets AirPassengers (`air`, monthly, 1949–1960) and the Grunfeld investment data (`grunfeld.csv`: ten firms, `company`, `year` 1935–1954, `invest`, `mvalue`, `kstock`; `grunfeld3.csv`: the first three firms and `invest`), shipped as CSV files in `tests/data`.

### 1. Quick Example: `auto_arima()`

```python
import numpy  as np
import pandas as pd
import panelauto as pa

air = pd.read_csv("tests/data/air.csv")["y"].to_numpy()
fit = pa.auto_arima(air, m=12)
print(pa.arima_string(fit))
print(dict(zip(fit.coef_names, np.round(fit.coef, 4))))
print(fit.loglik, fit.aic, fit.aicc, fit.bic, fit.sigma2)
```

```text
ARIMA(2,1,1)(0,1,0)[12]
{'ar1': 0.596, 'ar2': 0.2143, 'ma1': -0.9819}
-504.9239 1017.8477 1018.1652 1029.3485 132.3447
```

The same as `forecast::auto.arima(AirPassengers)` in R (AICc = 1018.17, log likelihood = −504.92, σ² = 132.3) and `arimaauto air, r period(12)` in Stata.

### 2. Forecasts: `forecast_arima()`

```python
fc = pa.forecast_arima(fit, h=3, level=(80, 95))
fc["mean"], fc["lower"], fc["upper"]
```

```text
[445.6349 420.395  449.1983]
[[430.8903 423.0851]          [[460.3795 468.1847]
 [403.0907 393.9304]           [437.6993 446.8596]
 [429.7726 419.4892]]          [468.6241 478.9074]]
```

Point forecasts by the Kalman filter, intervals from the forecast variance and the unbiased innovation variance, as `forecast()` in R.

### 3. Exponential Smoothing: `ets()` and `forecast_ets()`

```python
e = pa.ets(air, m=12)
print(e.method, e.alpha, e.beta, e.gamma, e.phi, e.loglik, e.aicc)
f = pa.forecast_ets(e, h=3)
print(f["mean"], f["upper"][:, 1])
pd.DataFrame(e.models)[["method", "loglik", "aicc"]].sort_values("aicc").head()
```

```text
ETS(M,Ad,M) 0.7096 0.0204 0.0001 0.98 -679.5832 1400.6384
[441.7692 434.0554 496.523 ] [475.6823 475.2616 551.5492]
     method      loglik        aicc
ETS(M,Ad,M) -679.583216 1400.638432
 ETS(M,A,M) -682.403619 1403.664381
 ETS(M,N,M) -715.657197 1465.064394
 ETS(A,N,A) -767.429539 1568.609078
 ETS(A,A,A) -765.935848 1570.728838
```

`e.models` lists all estimated models; `model="MAM"`, `damped=False`, `additive_only=True` or `ic="bic"` restrict the model space or change the criterion.

### 4. Bulk Search: `stepwise=False`

```python
b = pa.auto_arima(air, m=12, stepwise=False, ic="aic")
print(pa.arima_string(b), b.loglik)
```

```text
ARIMA(2,1,1)(2,1,0)[12] -502.8292
```

As `auto.arima(AirPassengers, stepwise = FALSE, ic = "aic")`.

### 5. Fixed Orders: `arima()`

```python
f5 = pa.arima(air, (0, 1, 1), (0, 1, 1), 12)          # the airline model
print(dict(zip(f5.coef_names, np.round(f5.coef, 4))), f5.loglik)
```

```text
{'ma1': -0.3087, 'sma1': -0.1074} -507.5014
```

`arima()` is R's `stats::arima()`: `method="CSS-ML"` (default), `"ML"` or `"CSS"`, `xreg` (regression with ARIMA errors), `include_mean`, `fixed` and `init`.

### 6. Differencing Tests

```python
pa.ndiffs(air), pa.nsdiffs(air, 12), pa.seasonal_strength(air, 12)
```

```text
1 1 0.940672
```

### 7. Tracing the Search: `trace=True`

```python
pa.auto_arima(np.log(air), m=12, trace=True)
```

```text
 ARIMA(2,1,2)(1,1,1)[12]                    : Inf
 ARIMA(0,1,0)(0,1,0)[12]                    : -434.799
 ARIMA(1,1,0)(1,1,0)[12]                    : -474.6299
 ARIMA(0,1,1)(0,1,1)[12]                    : -483.2101
 ARIMA(0,1,1)(0,1,0)[12]                    : -449.8857
 ...
 Best model: ARIMA(0,1,1)(0,1,1)[12]
```

`Inf` marks a model rejected by the root check, a non-stationary CSS fit or a failed fit.

### 8. A Panel of ARIMA Models: `panelauto()`

```python
d   = pd.read_csv("tests/data/grunfeld3.csv")
fit = pa.panelauto(d, "invest", ["company", "year"])
pa.as_data_frame(fit)
pa.panelauto_heterogeneity(fit)
pa.panelauto_forecast(fit, 2)
```

```text
                          variable  company     class  p  d  q  P  D  Q  period  constant      loglik         aic        aicc         bic  nobs  ncoef error
variable=invest;company=1   invest        1  ArimaFit  0  1  0  0  0  0       1      True -117.682389  239.364778  240.114778  241.253656    19      1  None
variable=invest;company=2   invest        2  ArimaFit  0  1  0  0  0  0       1     False -116.140309  234.280619  234.515913  235.225058    19      0  None
variable=invest;company=3   invest        3  ArimaFit  0  1  0  0  0  0       1     False  -91.469776  184.939551  185.174845  185.883990    19      0  None

  variable order  series  distinct  mode  modal_share  mean   sd
0   invest     p       3         1   0.0          1.0   0.0  0.0
1   invest     d       3         1   1.0          1.0   1.0  0.0
...
  variable  company  step    time         mean        lower        upper
0   invest        1     1  1955.0  1548.231578  1309.621382  1786.841775
1   invest        1     2  1956.0  1609.763157  1272.317381  1947.208932
2   invest        2     1  1955.0   459.299990   245.158810   673.441170
3   invest        2     2  1956.0   459.299990   156.458629   762.141351
4   invest        3     1  1955.0   189.600010   131.149155   248.050865
5   invest        3     2  1956.0   189.600010   106.938019   272.262001
```

The same table as `summary(panelauto(...))` in R and `r(models)`, `r(heterogeneity)` and `r(forecasts)` of `xtarimau invest if company <= 3, r forecast(2) heterogeneity` in Stata.

### 9. A Panel of ETS Models

```python
e = pa.panelauto(d, "invest", ["company", "year"], estimate=pa.ets)
pa.as_data_frame(e)[["company", "error_type", "trend", "damped", "season", "alpha", "loglik", "aicc", "bic", "ncoef"]]
pa.panelauto_heterogeneity(e)
```

```text
                           company error_type trend  damped season     alpha      loglik        aicc         bic  ncoef
variable=invest;company=1        1          M     N   False      N  0.999900 -123.565874  254.631747  256.118944      2
variable=invest;company=2        2          A     N   False      N  0.413141 -123.334890  254.169780  255.656977      2
variable=invest;company=3        3          A     N   False      N  0.999900  -97.350002  202.200004  203.687201      2

  variable       order  series  distinct  mode  modal_share      mean       sd
0   invest  error_type       3         2   1.0     0.666667  1.333333  0.57735
1   invest       trend       3         1   0.0     1.000000  0.000000  0.00000
2   invest      damped       3         1   0.0     1.000000  0.000000  0.00000
3   invest      season       3         1   0.0     1.000000  0.000000  0.00000
```

The components are coded `error_type` 1 A, 2 M; `trend` and `season` 0 N, 1 A, 2 M; `damped` 0 or 1, as in Stata's `xtetsu`.

### 10. Backcasting: `reverse=True`

```python
b = pa.panelauto(d, "invest", ["company", "year"], reverse=True)
pa.panelauto_forecast(b, 2)
```

```text
  variable  company  step  time        mean       lower       upper
0   invest        1     1   NaN  256.068432   17.457193  494.679670
1   invest        1     2   NaN  194.536853 -142.910397  531.984103
2   invest        2     1   NaN  209.899990   -4.241269  424.041249
...
```

Backcasts for 1934 and 1933: `step` counts the periods before the first observation.

### 11. Failing Series: `on_error`

```python
broken = d.copy()
broken.loc[broken["company"] == 2, "invest"] = np.nan
res = pa.panelauto(broken, "invest", ["company", "year"], on_error="warn")
pa.as_data_frame(res)[["company", "p", "d", "q", "error"]]
```

```text
                           company    p    d    q                 error
variable=invest;company=1        1  0.0  1.0  0.0                  None
variable=invest;company=2        2  NaN  NaN  NaN  All data are missing
variable=invest;company=3        3  0.0  1.0  0.0                  None
```

A failing series stops (`"stop"`, the default), is kept with its error message (`"warn"`) or is left out (`"skip"`).

### 12. Pre- and Post-Estimation

```python
def post(data, model, variable):
    data = data.copy()
    data[variable + "_fit"] = model.fitted
    return {"data": data, "model": model}

fit = pa.panelauto(d, "invest", ["company", "year"], postestimation=post)
fit.data.head(3)
```

```text
   company  year     invest  invest_fit
0        1  1935  317.60001  317.343942
1        1  1936  391.79999  379.131588
2        1  1937  410.60001  453.331568
```

`preestimation(data)` returns the transformed data of a group; `postestimation(data, model[, variable])` returns a dict with `data` and `model`, and the new variables are collected in `fit.data`.

### 13. Regression with ARIMA Errors: `xreg`

```python
usacc = pd.read_csv("tests/data/usacc.csv")["y"].to_numpy()
trend = np.arange(1, len(usacc) + 1, dtype=float).reshape(-1, 1)
f = pa.auto_arima(usacc, m=12, xreg=trend, xreg_names=["trend"])
print(pa.arima_string(f), dict(zip(f.coef_names, np.round(f.coef, 4))), f.aicc)
pa.forecast_arima(f, h=2, xreg=np.array([[73.0], [74.0]]))["mean"]
```

```text
Regression with ARIMA(1,0,0)(1,0,0)[12] errors {'ar1': 0.732, 'sar1': 0.8509, 'intercept': 9717.7498, 'trend': -14.216} 1076.5119
[8259.006 7335.034]
```

R's `auto.arima(USAccDeaths, xreg = cbind(trend = 1:72))` selects the same model with AICc = 1076.512 and forecasts 8259.006 and 7335.035. With an intercept and a regressor, both rotate the regressors by their SVD before optimizing, and the likelihood is flat along that ridge: the coefficients agree to about 3·10⁻⁴ relative.

### 14. Gaps in the Time Dimension: `gaps`

```python
g = d[~((d["company"] == 1) & d["year"].isin([1940, 1941]))]   # two missing years
pa.panelauto(g, "invest", ["company", "year"])                  # gaps="warn"
fill = pa.panelauto(g, "invest", ["company", "year"], gaps="fill")
pa.as_data_frame(fill)[["company", "p", "d", "q", "nobs", "aicc"]]
pa.panelauto(g, "invest", ["company", "year"], gaps="stop")
```

```text
UserWarning: Unequally spaced values of 'year' in group company=1; the series is treated as equally spaced.
                           company  p  d  q  nobs        aicc
variable=invest;company=1        1  0  2  1    16  205.429951
variable=invest;company=2        2  0  1  0    19  234.515913
variable=invest;company=3        3  0  1  0    19  185.174845
PanelAutoError: Unequally spaced values of 'year' in group company=1. Use gaps = 'warn' or 'fill'.
```

With `"fill"`, the two missing years are NaN, which the Kalman filter skips; the table is the same as in R.

### 15. Summaries Only: `keep_models=False`

```python
k = pa.panelauto(d, "invest", ["company", "year"], keep_models=False)
pa.as_data_frame(k)            # available
pa.panelauto_forecast(k, 2)    # PanelAutoError: The models were dropped (keep_models = False).
```

For large panels, `keep_models=False` keeps the table and drops the fitted models; `save="result.pkl"` pickles the result.

### 16. Fitted Values, Residuals and All ETS Models

```python
ukgas = pd.read_csv("tests/data/ukgas.csv")["y"].to_numpy()
m = pa.ets(ukgas, m=4)
m.method, m.aicc
pd.DataFrame(m.models)[["method", "aicc"]].sort_values("aicc").head(3)
m.fitted[:3], m.residuals[:3]
```

```text
('ETS(M,A,M)', 1256.5583)
     method        aicc
 ETS(M,A,M) 1256.558294
ETS(M,Ad,M) 1261.244774
 ETS(M,N,M) 1286.535761
[166.448 132.839  82.44 ] [-0.0381 -0.0236  0.0286]
```

The residuals of a multiplicative-error model are relative errors (y − ŷ)/ŷ, as in R.

### 17. The Examples of Stata's `xtarimau` and `xtetsu`

The R-compatible examples of the Stata help files of [`xtarimau`](https://github.com/econcz/stata-xtarimau) (Examples 6 and 7) and [`xtetsu`](https://github.com/econcz/stata-xtetsu) (Examples 5 and 6) use all ten firms of the Grunfeld data (`tests/data/grunfeld.csv`). The Stata command is shown in the comment above each call.

```python
d  = pd.read_csv("tests/data/grunfeld.csv")
d3 = d[d["company"] <= 3]
arima_cols = ["company", "p", "d", "q", "constant", "aicc"]

# xtarimau invest if company <= 3, r forecast(2) heterogeneity
r = pa.panelauto(d3, "invest", ["company", "year"])
pa.as_data_frame(r)[arima_cols]
pa.panelauto_forecast(r, 2)
```

```text
 company  p  d  q  constant       aicc
       1  0  1  0      True 240.114778
       2  0  1  0     False 234.515913
       3  0  1  0     False 185.174845
variable  company  step   time        mean       lower       upper
  invest        1     1 1955.0 1548.231578 1309.621382 1786.841775
  invest        1     2 1956.0 1609.763157 1272.317381 1947.208932
  invest        2     1 1955.0  459.299990  245.158810  673.441170
  invest        2     2 1956.0  459.299990  156.458629  762.141351
  invest        3     1 1955.0  189.600010  131.149155  248.050865
  invest        3     2 1956.0  189.600010  106.938019  272.262001
```

```python
# xtarimau invest if company <= 3, r reverse forecast(1)
b = pa.panelauto(d3, "invest", ["company", "year"], reverse=True)
pa.panelauto_forecast(b, 1)          # backcasts of 1934
```

```text
variable  company  step  time       mean      lower      upper
  invest        1     1   NaN 256.068432  17.457193 494.679670
  invest        2     1   NaN 209.899990  -4.241269 424.041249
  invest        3     1   NaN  33.099998 -25.350917  91.550913
```

```python
# xtarimau invest, r heterogeneity
pa.panelauto_heterogeneity(pa.panelauto(d, "invest", ["company", "year"]))
```

```text
variable order  series  distinct  mode  modal_share  mean       sd
  invest     p      10         1   0.0          1.0   0.0 0.000000
  invest     d      10         2   1.0          0.9   1.1 0.316228
  invest     q      10         2   0.0          0.9   0.1 0.316228
  invest     P      10         1   0.0          1.0   0.0 0.000000
  invest     D      10         1   0.0          1.0   0.0 0.000000
  invest     Q      10         1   0.0          1.0   0.0 0.000000
```

```python
# xtarimau mvalue, r ic(bic)
m = pa.panelauto(d, "mvalue", ["company", "year"], ic="bic")
pa.as_data_frame(m)[["company", "p", "d", "q", "constant", "bic"]]

# xtarimau invest, r nostepwise approximation(false)
x = pa.panelauto(d, "invest", ["company", "year"], stepwise=False,
                 approximation=False)
pa.as_data_frame(x)[arima_cols]
```

```text
 company  p  d  q  constant        bic
       1  0  0  0      True 334.009798
       2  0  0  0      True 290.019225
       3  0  0  1      True 300.180924
       4  0  0  0      True 264.879649
       5  0  1  0     False 188.793324
       6  0  2  1     False 202.245392
       7  0  0  1      True 192.001878
       8  0  1  0     False 246.049014
       9  1  0  0      True 229.207207
      10  0  0  1      True 149.992345
 company  p  d  q  constant       aicc
       1  0  1  0      True 240.114778
       2  3  1  0     False 233.526972
       3  0  1  0     False 185.174845
       4  0  1  0     False 174.121517
       5  0  1  1     False 154.461711
       6  0  2  1     False 135.656044
       7  0  1  0     False 150.758850
       8  3  1  0      True 149.741728
       9  0  1  0     False 144.869327
      10  2  1  0     False  53.476429
```

```python
ets_cols = ["company", "error_type", "trend", "damped", "season"]

# xtetsu invest, heterogeneity
pa.panelauto_heterogeneity(pa.panelauto(d, "invest", ["company", "year"],
                                        estimate=pa.ets))

# xtetsu invest if company <= 3, forecast(2) heterogeneity
e = pa.panelauto(d3, "invest", ["company", "year"], estimate=pa.ets)
pa.as_data_frame(e)[ets_cols + ["aicc"]]
pa.panelauto_forecast(e, 2)

# xtetsu invest if company <= 3, reverse forecast(1)
pa.panelauto_forecast(pa.panelauto(d3, "invest", ["company", "year"],
                                   estimate=pa.ets, reverse=True), 1)

# xtetsu mvalue, ic(bic) model(ZZN)
em = pa.panelauto(d, "mvalue", ["company", "year"], estimate=pa.ets,
                  ic="bic", model="ZZN")
pa.as_data_frame(em)[ets_cols + ["bic"]]
```

```text
variable      order  series  distinct  mode  modal_share  mean       sd
  invest error_type      10         2   2.0          0.6   1.6 0.516398
  invest      trend      10         2   0.0          0.7   0.3 0.483046
  invest     damped      10         1   0.0          1.0   0.0 0.000000
  invest     season      10         1   0.0          1.0   0.0 0.000000
 company error_type trend  damped season       aicc
       1          M     N   False      N 254.631747
       2          A     N   False      N 254.169780
       3          A     N   False      N 202.200004
variable  company  step   time       mean      lower       upper
  invest        1     1 1955.0 1486.68174 836.904170 2136.459309
  invest        1     2 1956.0 1486.68174 556.451372 2416.912107
  invest        2     1 1955.0  535.82419 315.635532  756.012849
  invest        2     2 1956.0  535.82419 297.583940  774.064441
  invest        3     1 1955.0  189.59900 129.545231  249.652769
  invest        3     2 1956.0  189.59900 104.674392  274.523608
variable  company  step  time       mean      lower      upper
  invest        1     1   NaN 322.420088 187.104950 457.735226
  invest        2     1   NaN 209.914544 -10.096285 429.925373
  invest        3     1   NaN  33.101189 -26.952727  93.155106
 company error_type trend  damped season        bic
       1          A     N   False      N 340.164633
       2          A     N   False      N 296.174063
       3          A     N   False      N 307.391232
       4          M     N   False      N 271.034048
       5          M     N   False      N 205.575358
       6          M     A   False      N 225.708018
       7          M     N   False      N 196.302524
       8          A     N   False      N 267.018607
       9          A     N   False      N 233.828850
      10          A     N   False      N 156.961541
```

Keyword arguments that `panelauto()` does not use (here `ic`, `stepwise`, `approximation` and `model`) are passed to the estimator, as Stata passes the options of `arimaauto` and `etsauto`. Stata's `if` and `in` correspond to subsetting the data frame. The default mode of Stata's `arimaauto` (without `r`), with its HEGY, DF-GLS and KPSS tests, has no counterpart in Python.

## User Reference

The docstrings of the .py source files describe every function, its parameters and its results; this section summarizes them.

### Automatic ARIMA: `auto_arima()`

```python
auto_arima(y, m=1, d=None, D=None, max_p=5, max_q=5, max_P=2, max_Q=2,
           max_order=5, max_d=2, max_D=1, start_p=2, start_q=2, start_P=1,
           start_Q=1, stationary=False, seasonal=True, ic="aicc",
           stepwise=True, nmodels=94, trace=False, approximation=None,
           method=None, truncate=None, xreg=None, xreg_names=None,
           allowdrift=True, allowmean=True) -> ArimaFit
```

Finds the best ARIMA model of a time series, as `auto.arima()` of the R package forecast.

**Parameters:**
`y` : *array_like*<br>
the time series; missing values as NaN (leading missing values are dropped).

`m` : *int*, default = *1*<br>
the seasonal period (R's `frequency()`); 1 for non-seasonal data. Non-integer periods are rounded.

`d`, `D` : *int* or *None*, default = *None*<br>
fixed orders of regular and seasonal differencing; estimated by `ndiffs()` and `nsdiffs()` if *None*.

`max_p`, `max_q`, `max_P`, `max_Q` : *int*, defaults = *5, 5, 2, 2*<br>
largest orders searched (further limited by n/3, n/(3m) and, in seasonal models, by m − 1).

`max_order` : *int*, default = *5*<br>
largest p + q + P + Q of the bulk search (`stepwise=False`).

`max_d`, `max_D` : *int*, defaults = *2, 1*<br>
largest numbers of differences.

`start_p`, `start_q`, `start_P`, `start_Q` : *int*, defaults = *2, 2, 1, 1*<br>
orders of the first model of the stepwise search.

`stationary` : *bool*, default = *False*<br>
restrict the search to stationary models (d = D = 0).

`seasonal` : *bool*, default = *True*<br>
allow seasonal models (if *False*, m is treated as 1).

`ic` : *str*, default = *"aicc"*<br>
selection criterion: *"aicc"*, *"aic"* or *"bic"* (AIC for n ≤ 3).

`stepwise` : *bool*, default = *True*<br>
the stepwise search of Hyndman and Khandakar (2008); *False* fits all models up to `max_order`.

`nmodels` : *int*, default = *94*<br>
maximum number of models of the stepwise search.

`trace` : *bool*, default = *False*<br>
print every model and its criterion (Inf for a rejected model), as R does.

`approximation` : *bool* or *None*, default = *None*<br>
select with CSS criteria and refit the best models by ML; by default *True* if n > 150 or m > 12.

`method` : *str* or *None*, default = *None*<br>
fitting method of all models: *"CSS-ML"*, *"ML"* or *"CSS"*; by default CSS-ML (CSS with the approximation).

`truncate` : *int* or *None*, default = *None*<br>
with the approximation, use only the last `truncate` observations, as R; the forecasts continue the truncated series (in models with a drift, `forecast()` in R counts the time from the full series).

`xreg` : *np.ndarray* or *None*, default = *None*<br>
regressors (n × k) of a regression with ARIMA errors; constant columns are ignored for the choice of the differences, and a rank-deficient matrix raises an error.

`xreg_names` : *list* of *str* or *None*, default = *None*<br>
names of the regressors (default *"xreg"*, *"xreg1"*, …).

`allowdrift`, `allowmean` : *bool*, default = *True*<br>
allow a drift (d + D = 1) or a mean (d + D = 0).

**Returns:**
*ArimaFit*: the best model, see below. Raises *PanelAutoError* if no model can be fitted.

### Fixed Orders: `arima()`

```python
arima(x, order=(0, 0, 0), seasonal=(0, 0, 0), period=1, xreg=None,
      include_mean=True, transform_pars=True, fixed=None, init=None,
      method="CSS-ML", n_cond=None, optim_method="BFGS", kappa=1e6,
      xreg_names=None) -> ArimaFit
```

Fits an ARIMA(p,d,q)(P,D,Q)[period] model as R's `stats::arima()`.

**Parameters:**
`x` : *array_like*<br>
the time series; missing values as NaN (they force *"ML"*).

`order`, `seasonal` : *tuple* of 3 *int*<br>
(p, d, q) and (P, D, Q).

`period` : *int*, default = *1*<br>
the seasonal period.

`xreg` : *np.ndarray* or *None*<br>
regressors; with more than one column, they are rotated by their SVD for the fit (as R does).

`include_mean` : *bool*, default = *True*<br>
an intercept if the model is not differenced.

`transform_pars` : *bool*, default = *True*<br>
optimize the AR parameters on the stationary scale.

`fixed` : *np.ndarray* or *None*<br>
fixed values of the coefficients (NaN = estimated), in the order ar, ma, sar, sma, intercept, xreg.

`init` : *np.ndarray* or *None*<br>
starting values (NaN = default).

`method` : *str*, default = *"CSS-ML"*<br>
*"CSS-ML"*, *"ML"* or *"CSS"*.

`n_cond` : *int* or *None*<br>
initial observations ignored by CSS (at least p + mP).

`kappa` : *float*, default = *1e6*<br>
prior variance of the diffuse states of the differences.

**Returns:**
*ArimaFit*, a *dict* with attribute access: `coef`, `coef_names`, `sigma2`, `var_coef`, `mask` (estimated coefficients), `loglik`, `aic` (NaN for CSS), `arma` = [p, q, P, Q, m, d, D], `residuals` (standardized innovations), `code` (0 if `optim` converged), `n_cond`, `nobs` (observations used), `model` (the state space form: `phi`, `theta`, `Delta`, `Z`, `a`, `P`, `T`, `V`, `h`, `Pn`) and `method`. After `auto_arima()`, also `aic`, `aicc`, `bic`, `constant`, `xreg`, `xreg_names`, `x` (the series), `fitted` (x − residuals), `m` and `ic_name`.

### Forecasts: `forecast_arima()` and `forecast_ets()`

```python
forecast_arima(fit, h=10, level=(80, 95), xreg=None) -> dict
forecast_ets(fit, h=10, level=(80, 95)) -> dict
```

**Parameters:** `fit` (an *ArimaFit* or *EtsFit*), `h` (*int*, the horizon), `level` (*float* or sequence, the levels of the intervals in percent), `xreg` (*np.ndarray*, h × k future values of the regressors of an ARIMA model).

**Returns:** a *dict* with `mean` (h), `lower` and `upper` (h × len(level)), `level`, and `se` (ARIMA) or `var` (ETS; NaN for a multiplicative trend).

### Exponential Smoothing: `ets()`

```python
ets(y, m=1, model=None, damped=None, additive_only=False,
    allow_multiplicative_trend=False, restrict=True, ic="aicc",
    bounds="both", lower=(1e-4, 1e-4, 1e-4, 0.8),
    upper=(0.9999, 0.9999, 0.9999, 0.98), nmse=3) -> EtsFit
```

Finds the best exponential smoothing state space model, as `ets()` of the R package forecast.

**Parameters:**
`y` : *array_like*<br>
the time series; missing values as NaN.

`m` : *int*, default = *1*<br>
the seasonal period; seasonal models need 2 ≤ m ≤ 24 and n > m.

`model` : *str* or *None*, default = *None* (*"ZZZ"*, but simple exponential smoothing for a constant series)<br>
three letters of the error (A, M, Z), the trend (N, A, M, Z) and the season (N, A, M, Z); Z lets the function choose.

`damped` : *bool* or *None*, default = *None*<br>
damped trends only (*True*), none (*False*) or both (*None*).

`additive_only`, `allow_multiplicative_trend`, `restrict` : *bool*, defaults = *False, False, True*<br>
restrict the space to additive models, add multiplicative trends, exclude the models with infinite variance.

`ic` : *str*, default = *"aicc"*<br>
selection criterion: *"aicc"*, *"aic"* or *"bic"*.

`bounds` : *str*, default = *"both"*<br>
parameter space: *"usual"* (the `lower`/`upper` bounds), *"admissible"* or *"both"*.

`lower`, `upper` : sequence of 4 *float*<br>
bounds of α, β, γ and φ.

`nmse` : *int*, default = *3*<br>
horizon (1–30) of the average multistep mean squared error `amse`.

**Returns:**
*EtsFit*, a *dict* with attribute access: `method` (e.g. *"ETS(M,Ad,M)"*), `components` (error, trend, season, damped), `error` (1 A, 2 M), `trend` and `season` (0 N, 1 A, 2 M), `damped`, `m`, `par` (parameters and initial states, R's `$par`), `alpha`, `beta`, `gamma`, `phi` (*None* if absent), `initstate`, `states` ((n + 1) × states), `lik`, `loglik`, `aic`, `aicc`, `bic`, `mse`, `amse`, `sigma2`, `residuals`, `fitted`, `nobs`, `k`, `models` (all estimated models as dicts), `ic` and `x`.

### Differencing Tests

```python
ndiffs(x, alpha=0.05, max_d=2) -> int
nsdiffs(x, m, max_D=1) -> int
seasonal_strength(y, m) -> float
na_interp(x, m=1) -> numpy.ndarray
is_constant(x) -> bool
```

`ndiffs()` and `nsdiffs()` are forecast's functions with `test = "kpss"` and `test = "seas"`; `seasonal_strength()` is `seas.heuristic()`, which first fills missing values with `na_interp()`, forecast's `na.interp()` (linear interpolation, or a robust STL decomposition for seasonal series); `is_constant()` is forecast's `is.constant()` (a mean relative difference of at most 1.5·10⁻⁸). As in R, `seasonal_strength()` raises a *ValueError* for at most two seasonal periods, `na_interp()` for fewer than two observed values, and a strength of 0/0 is NaN; `nsdiffs()` then warns and uses no seasonal difference.

### Panels: `panelauto()`

```python
panelauto(data, vars, dimensions, estimate=None, frequency=1,
          preestimation=None, postestimation=None, gaps="warn",
          time_step=None, on_error="stop", reverse=False, progress=False,
          keep_models=True, save=None, **kwargs) -> PanelAutoResult
```

**Parameters:**
`data` : *pandas.DataFrame*<br>
the data in long format.

`vars` : *str* or *list* of *str*<br>
the numeric variables to model.

`dimensions` : *str* or *list* of *str*<br>
the grouping dimensions followed by the time dimension; their combinations must be unique and not missing. Numeric and datetime time values are supported; datetimes at a `frequency` of 1, 4 or 12 are counted in calendar years, quarters or months (as R does), so that monthly dates are equally spaced and forecast times are the next periods (e.g. 2005-01-01, 2005-02-01).

`estimate` : *callable* or *None*, default = *None*<br>
a function of the series (a *np.ndarray*, NaN for missing values); *None* is `auto_arima`. If it has a parameter `m`, `frequency` is passed to it.

`frequency` : *int*, default = *1*<br>
the seasonal period of the series.

`preestimation` : *callable* or *None*<br>
a function of the data of a group returning the transformed data (same rows and dimension values).

`postestimation` : *callable* or *None*<br>
a function of (data, model) or (data, model, variable) returning `{"data": ..., "model": ...}`; new variables are collected in the result.

`gaps` : *str*, default = *"warn"*<br>
unequally spaced time values: *"warn"* (treated as equally spaced), *"stop"* or *"fill"* (NaN in the missing periods; values between periods raise an error).

`time_step` : *float* or *None*<br>
the length of a period in the units of the time dimension (nanoseconds for datetimes); by default the smallest difference.

`on_error` : *str*, default = *"stop"*<br>
a failing estimation: *"stop"*, *"warn"* (kept with its message) or *"skip"*.

`reverse` : *bool*, default = *False*<br>
estimate every series in reverse time order, so that forecasts are backcasts.

`progress` : *bool*, default = *False*<br>
report the number of estimated groups.

`keep_models` : *bool*, default = *True*<br>
keep the fitted models; *False* keeps their summary only (no forecasts).

`save` : *str* or *None*<br>
pickle the result to this file.

`**kwargs`<br>
further arguments of `estimate`.

**Returns:**
*PanelAutoResult*, a *dict* with `data` (the data with the variables added by pre- and post-estimation), `models` (one record per series, keyed by *"variable=…;dimension=…"*: `variable`, `group`, `model`, `error`, `last_time`, `step`) and `info` (`dimensions`, `group_dimensions`, `time_dimension`, `frequency`, `reverse`, `groups`, `summary`).

### Results of `panelauto()`

```python
as_data_frame(x) -> pandas.DataFrame
summary(x) -> dict
panelauto_heterogeneity(x) -> pandas.DataFrame
panelauto_forecast(x, h=1, level=95) -> pandas.DataFrame
```

`as_data_frame()` gives one row per series: `variable`, the grouping dimensions (renamed `group_<name>` if they clash with an output column), `class`, `p`, `d`, `q`, `P`, `D`, `Q`, `period`, `constant`, `loglik`, `aic`, `aicc`, `bic`, `nobs`, `ncoef` (number of coefficients without σ²), for ETS fits `error_type`, `trend`, `damped`, `season`, `m`, `alpha`, `beta`, `gamma`, `phi`, `sigma2`, and `error` (the message of a failed estimation). `summary()` returns `models` and `heterogeneity`. `panelauto_heterogeneity()` gives, for every variable and order or ETS component, `series`, `distinct`, `mode`, `modal_share`, `mean` and `sd`. `panelauto_forecast()` gives `variable`, the grouping dimensions, `step`, `time` (NaN with `reverse=True`), `mean`, `lower` and `upper`.

### R's `optim()`: `optim()`

```python
optim(par, fn, method="BFGS", hessian=False, maxit=None, parscale=None,
      ndeps=None, reltol=sqrt(eps), abstol=-inf) -> dict
```

The BFGS (`vmmin`) and Nelder–Mead (`nmmin`) minimizers of R with numerical gradients and `optimhess()`; returns `par`, `value`, `convergence`, `fncount`, `grcount` and `hessian`.

## Warnings and Troubleshooting

### Warnings

| Message | Meaning |
|---|---|
| *possible convergence problem: optim gave code = 1* | BFGS reached its iteration limit in `arima()` (suppressed inside `auto_arima()`, as R's `suppressWarnings()`). |
| *some AR parameters were fixed: setting transform_pars = False* | `fixed` contains AR coefficients, which cannot be transformed. |
| *Stepwise search was stopped early due to reaching the model number limit* | `nmodels` was reached; increase it or use `stepwise=False`. |
| *Unequally spaced values of '…' in group …; the series is treated as equally spaced.* | `gaps="warn"` found gaps; use `gaps="fill"` or `time_step`. |
| *Estimation failed for variable=…: …* | `on_error="warn"`: the record keeps the message in `error`. |

### Errors (*PanelAutoError*)

| Message | Cause and remedy |
|---|---|
| *No suitable ARIMA model found* | every model was rejected (roots, variances, failed fits); try `approximation=False`, other `max_*` or `d`/`D`. |
| *All data are missing*, *Not enough data to proceed* | the series is empty after removing missing values or differencing. |
| *xreg is rank deficient* | the regressors (with an intercept) are collinear. |
| *non-stationary AR part from CSS* | raised by `arima()` with `method="CSS-ML"`; inside `auto_arima()` the model is rejected. Use `method="ML"` for a single fit. |
| *system is computationally singular* | the Hessian is singular; the model is over-parameterized. |
| *not enough observations* (`ets()`) | the series is too short even for the fallback to `HoltWinters()`; restrict `model`. |
| *Nonseasonal data*, *Frequency too high*, *Forbidden model combination*, *Inappropriate model for data with negative or zero values* | invalid `model` for the data in `ets()`. |
| *Each combination of dimension variables must identify a unique observation.* | duplicate keys in `panelauto()`. |
| *… fall in the same period or between periods, so gaps = 'fill' cannot place them on a grid.* | the time values are not on a grid of `time_step`. |
| *The models were dropped (keep_models = False).* | `panelauto_forecast()` needs the models. |

**Speed.** The first call of a session compiles the Numba kernels (a few seconds). Seasonal series with large m are slow in exact ML, as in R; `approximation=True` speeds up the search.

## Correspondence with R and Stata

| Reference | pypanelauto 1.2.0 |
|---|---|
| `auto.arima()` (forecast 9.1.0) on AirPassengers, log(AirPassengers), UKgas, lynx, USAccDeaths, WWWusage, nottem, sunspot.year, austres, ldeaths, uspop | the same model and constant, AICc identical to 10⁻⁷ |
| `ets()` on the same 11 series | the same model, AICc identical to 10⁻⁷, forecasts and intervals identical |
| `stats::arima()` with fixed orders | log likelihood and coefficients identical |
| `rpanelauto::panelauto()` 1.1.0 (Grunfeld) | `as.data.frame()`, heterogeneity, forecasts and backcasts identical |
| Stata `arimaauto, r`, `etsauto`, `xtarimau, r`, `xtetsu` | the same models in 105 annual, quarterly and monthly series; the criteria agree within 10⁻⁷ and the forecasts within 10⁻⁵ (relative) |
| PanelAuto.jl 1.2.0 | the same results except for rounding |

These results are asserted by the test suite (`pytest tests`). For comparison, the Python packages statsforecast 2.1.1 (`AutoARIMA`, `AutoETS`) and pmdarima 2.1.1 (`auto_arima`) selected the R model for 7, 4 and 3 of the 11 series.

## Limitations

- Only the default tests of `auto.arima()` are implemented (KPSS for d, the seasonal strength for D); the ADF, PP, OCSB, HEGY and Canova–Hansen tests, Box–Cox transformations (`lambda`) and parallel search are not.
- `ets()`: a very short series (n ≤ #parameters + 4) and a constant series get the model of `HoltWinters()`, as in R; it has no likelihood, so its criteria are `NaN` and `fit.holtwinters` is `True`. If a seasonal model is given for less than two periods, R returns a model without values, and the port falls back to a model without a season. Fixed smoothing parameters and optimization criteria other than the likelihood are not available; models with a multiplicative trend, or with an additive error and a multiplicative season, have point forecasts only.
- `auto_arima()` in seasonal models of incomplete series: R's optimizer may stop on rounding errors, and a candidate is then rejected. In a test of 109 short, constant and incomplete series, R selected another model in one; it also changed its own selection there when the data were multiplied by 1 + 10⁻¹³.
- `ets()` without a trend but with a season: the admissibility test of R's `ets()` compares a root that is exactly 1 with 1 + 10⁻¹⁰ but computes it to about 10⁻¹⁰ only, so that R rejects some admissible parameters near the lower bounds of α and γ by rounding. The port computes the roots more precisely, and its Nelder–Mead path can then end at another point. In a test of 138 seasonal series, the AICc differed in 12 (by less than 0.5%, in 10 of them in favor of the port), the forecasts by less than 0.2%, and one selected model. With many missing values at the start, the likelihood of a model with multiplicative errors can grow without limit, and the selected model then depends on rounding, in R too.
- `panelauto()` estimates the panels sequentially (R's `parallel_panels` is not available; `progress=True` reports the groups) and measures time in the units of the time dimension (R's `ts` uses decimal years for calendar data); the time of a forecast is the last time plus multiples of the step, also with gaps (rpanelauto before version 1.1.2 counts from the first observation then).

## What's New in 1.2.0

Version 1.2.0 follows forecast 9.1.0:

- `auto_arima()`: the stepwise search goes on without a constant if the null model without one is the best starting model, so another model can be selected.
- `forecast_ets()`: corrected forecasts and intervals of ETS(M,Ad,M) and of damped multiplicative trends, and corrected intervals of ETS(A,N,A) and ETS(M,N,A) more than one season ahead.
- `truncate` applies to all models of the search, as in R.
- `ets()` reports the period of the data in `m` also for models without a season, as R.
- `ets()` accepts missing values, constant series and very short series and gives the models of R.

Version 1.1.0 was the first release:

- `auto_arima()`, `arima()`, `forecast_arima()`: R's `auto.arima()`, `stats::arima()` and `forecast.Arima()`, with R's Kalman filter, CSS, parameter transforms and `optim()` minimizers.
- `ets()`, `forecast_ets()`: R's `ets()` and `forecast.ets()`.
- `ndiffs()`, `nsdiffs()`, `seasonal_strength()`, `na_interp()`, `is_constant()`.
- `panelauto()`, `as_data_frame()`, `summary()`, `panelauto_heterogeneity()`, `panelauto_forecast()`: rpanelauto 1.1.0 in Python.

See [CHANGELOG.md](https://github.com/econcz/pypanelauto/blob/main/CHANGELOG.md).

## Citing

Bolotov, I. (2026). *pypanelauto: Automatic ARIMA and Exponential Smoothing Estimation in Time Series and Multidimensional Panels*. Python package version 1.2.0. <https://github.com/econcz/pypanelauto>

## Acknowledgments

The port of the R sources (stats::arima, optim, forecast's auto.arima and ets) — code, tests and documentation — was prepared with the assistance of Claude (Anthropic), an AI assistant.

## Bibliography

- Cleveland, R. B., Cleveland, W. S., McRae, J. E., & Terpenning, I. (1990). STL: A seasonal-trend decomposition procedure based on loess. *Journal of Official Statistics*, 6(1), 3–73.
- Gardner, G., Harvey, A. C., & Phillips, G. D. A. (1980). Algorithm AS 154: An algorithm for exact maximum likelihood estimation of autoregressive-moving average models by means of Kalman filtering. *Applied Statistics*, 29, 311–322.
- Hyndman, R. J., Koehler, A. B., Snyder, R. D., & Grose, S. (2002). A state space framework for automatic forecasting using exponential smoothing methods. *International Journal of Forecasting*, 18, 439–454.
- Hyndman, R. J., Koehler, A. B., Ord, J. K., & Snyder, R. D. (2008). *Forecasting with Exponential Smoothing: The State Space Approach*. Springer.
- Hyndman, R. J., & Khandakar, Y. (2008). Automatic time series forecasting: the forecast package for R. *Journal of Statistical Software*, 27(3), 1–22.
- Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). Testing the null hypothesis of stationarity against the alternative of a unit root. *Journal of Econometrics*, 54, 159–178.
- Nash, J. C. (1990). *Compact Numerical Methods for Computers* (2nd ed.). Adam Hilger.

## License

MIT © Ilya Bolotov. See [LICENSE](LICENSE).
