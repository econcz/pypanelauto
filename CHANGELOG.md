# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [1.1.0] – 2026-12-11

The first release: the Python implementation of `auto.arima()` and `ets()` of the R package forecast (9.0) and of `panelauto()` of the R package rpanelauto (1.1.0). The preparation of version 1.1.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

### Added

- `arima()`: a line-by-line port of R's `stats::arima()` — the Kalman-filter likelihood (`ARIMA_Like`), the conditional sum of squares (`ARIMA_CSS`), the initial covariance of Gardner, Harvey and Phillips (1980) (`getQ0`), the parameter transforms and the CSS-ML, ML and CSS fits with R's `maInvert()` — returning an `ArimaFit`.
- `optim()`: the BFGS (`vmmin`) and Nelder–Mead (`nmmin`) minimizers of R's `optim()` with its central-difference gradient and `optimhess()`.
- `auto_arima()`: the Hyndman–Khandakar algorithm of `auto.arima()` with its default arguments — `nsdiffs(test = "seas")` with a port of R's STL, `ndiffs(test = "kpss")`, the stepwise search in R's order of neighbors, the bulk search (`stepwise=False`), the CSS approximation with the ML refit, drift and mean terms, regression with ARIMA errors (`xreg`), and `trace` output as in R.
- `forecast_arima()`: forecasts and prediction intervals as `forecast.Arima()`.
- `ets()` and `forecast_ets()`: the exponential smoothing state space models of `ets()` — model space, `initstate()`, the Nelder–Mead estimation, admissibility, selection by AICc, AIC or BIC — and the analytical forecast variances of the model classes 1–3.
- `panelauto()`, `as_data_frame()`, `summary()`, `panelauto_heterogeneity()` and `panelauto_forecast()`: the panel wrapper of rpanelauto 1.1.0 with calendar periods for dates at frequency 1, 4 and 12, `gaps`, `time_step`, `on_error`, `progress`, `reverse`, `preestimation`, `postestimation`, `keep_models` and `save`.
- `ndiffs()`, `nsdiffs()`, `seasonal_strength()`, `is_constant()`.
- `PanelAutoError`.
- Tests against the results of R (forecast 9.0.2, rpanelauto 1.1.0) on 11 R datasets and the Grunfeld data.
- The Grunfeld investment data (ten firms, Stata's `webuse grunfeld`) in the test data, on which the README (Example 17) and the docstring of `panelauto()` reproduce the R-compatible examples of the help files of Stata's `xtarimau` and `xtetsu`.

### Fixed
- With `stepwise=False`, a non-seasonal model of a seasonal series keeps the
  period in `arma`, as R, so that `as_data_frame()` reports, e.g., period 4
  (the bulk search reset it to 1).
- The likelihood and the conditional sum of squares divide by the number of
  finite innovations as R does: when a trial step leaves none, 0/0 is NaN and
  the optimizer backtracks. It raised `ZeroDivisionError`, so that, e.g., on
  `[66.9, 35.9, 67.7, 36.1, 69.1]` with `m=2` `auto_arima()` fell back to
  ARIMA(0,0,0)(0,1,0)[2] instead of R's ARIMA(1,0,0)(0,1,0)[2] with drift.

- `ets()`: a perfect fit (sum of squared errors 0, criterion −Inf) is selected as in R, so a linear trend such as 1, …, 36 gets ETS(A,A,N) and forecasts 37, 38, …, not a level-only model.
- `auto_arima()`: a constant or one-observation series no longer stops with a math domain error; as in R, it gets ARIMA(0,0,0) with loglik Inf and AIC, AICc and BIC −Inf. Two or three observations no longer divide by zero in the AICc or the residual variance; as in R, the result is Inf.
- `auto_arima()`: as `forecast::Arima()` in R, a constant series, a constant difference and one observation get AICc and BIC −Inf (they were missing), the drift of a constant difference is shown ("ARIMA(0,1,0) with drift"), and a series with missing values is constant only if all values are missing, as `is.constant()` in R (so 2, 4, NaN, 8, … gets the search of R, not a perfect fit).
- `nsdiffs()` and `seasonal_strength()`: missing values (e.g. from `gaps="fill"`) are interpolated by a port of R's `na.interp()` (with the robust STL of R's `stl(robust = TRUE)`, including its partial sort) and left out of the variances, as `seas.heuristic()` in R. The seasonal strength was NaN, which forced D = 1; `na_interp()` is new.
- `seasonal_strength()`, `nsdiffs()` and `na_interp()` follow the guards of R: a strength of 0/0 (a series of zeros with missing values) stays NaN instead of 1, so it gives D = 0, not D = 1; `seasonal_strength()` raises an error for at most two seasonal periods (as R's `stl()`), and `na_interp()` for fewer than two observed values (as R's `approx()`); `nsdiffs()` then warns and uses no seasonal difference, as R (it returned 1).
- `forecast_arima()`: a constant series gets the forecasts of `forecast.Arima()` in R, its first value without uncertainty, also with `allowmean=False` (they were 0 ± 9.8).
- `auto_arima()`: a constant difference gets the unbiased residual variance of `forecast::Arima()` in R (it was 0), so its prediction intervals agree with R.
- `auto_arima()`: a non-seasonal model of a seasonal series keeps the period of the series in `arma`, as R, so `as_data_frame()` reports `period` 4 or 12, not 1.
- `panelauto()`: groups that print alike (e.g. `1` and `"1"`) are kept apart; the second gets the label suffix `#2` instead of overwriting the first.

