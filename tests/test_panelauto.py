import math
import pathlib
import warnings
import numpy  as np
import pandas as pd
import pytest
import panelauto as pa

# reference results of R 4.5.3 with forecast 9.1.0 (auto.arima(), ets()) and
# rpanelauto 1.1.0 on the R datasets and three firms of the Grunfeld data

DATA = pathlib.Path(__file__).parent / "data"
REF  = pd.read_csv(DATA / "ref.csv")


def series(name):
    return pd.read_csv(DATA / f"{name}.csv")["y"].to_numpy(dtype=float)


def period(m):
    return int(m) if m >= 1 else 1


@pytest.mark.parametrize("row", REF.to_dict("records"), ids=REF["s"].tolist())
def test_auto_arima_as_r(row):
    fit = pa.auto_arima(series(row["s"]), m=period(row["m"]))
    a   = fit.arma
    assert "".join(str(a[i]) for i in (0, 5, 1, 2, 6, 3)) ==                  \
           str(row["arima"]).zfill(6)
    assert fit.constant == bool(row["drift"])
    assert math.isclose(fit.aicc, row["aicc_a"], rel_tol=1e-7)


@pytest.mark.parametrize("row", REF.to_dict("records"), ids=REF["s"].tolist())
def test_ets_as_r(row):
    fit = pa.ets(series(row["s"]), m=period(row["m"]))
    assert fit.method == row["ets"]
    assert math.isclose(fit.aicc, row["aicc_e"], rel_tol=1e-7)


def test_arima_fixed_orders_as_r():
    fit = pa.arima(series("air"), (2, 1, 1), (0, 1, 0), 12)
    assert math.isclose(fit.loglik, -504.92394, abs_tol=1e-4)
    np.testing.assert_allclose(fit.coef, [0.5960, 0.2143, -0.9819],
                               atol=1e-4)


def test_forecasts_as_r():
    fc = pa.forecast_ets(pa.ets(series("air"), m=12), 3)
    assert math.isclose(fc["mean"][2], 496.52295252, rel_tol=1e-6)
    assert math.isclose(fc["upper"][2, 1], 551.54920344, rel_tol=1e-6)


def test_changes_of_forecast_9_1_0():
    # the search goes on without a constant after the null model without one
    fit = pa.auto_arima(series("lake"))
    assert pa.arima_string(fit) == "ARIMA(2,1,1)"
    assert math.isclose(fit.aicc, 213.50605182, rel_tol=1e-7)
    np.testing.assert_allclose(pa.forecast_arima(fit, 2)["mean"],
                               [579.59855374, 579.22705085], rtol=1e-6)
    # leading missing values: the drift is aligned with the fitted series
    y = np.array([np.nan] * 3 + [21.5, 23.1, 24.2, 24.9, 27.3, 28.1, 30.6,
                 31.2, 33.4, 34.1, 35.9, 38.2, 38.8, 40.9, 42.0, 44.4, 45.1])
    fit = pa.auto_arima(y)
    np.testing.assert_allclose(pa.forecast_arima(fit, 3)["mean"],
                               [47.20084271, 48.22984970, 50.07895719],
                               rtol=1e-5)
    assert len(fit.x) == 17
    # a constant series with leading missing values
    fit = pa.auto_arima(np.array([np.nan] * 2 + [5.0] * 20))
    assert pa.forecast_arima(fit, 2)["mean"].tolist() == [5.0, 5.0]
    # the intervals of ETS(M,N,A) more than one season ahead
    fc = pa.forecast_ets(pa.ets(series("jj"), m=4, model="MNA"), 5)
    np.testing.assert_allclose(fc["lower"][:, 1], [5.83202663, 5.29518864,
                               5.79508821, 4.16279843, 2.28005411], rtol=1e-4)
    # a damped multiplicative trend
    fc = pa.forecast_ets(pa.ets(series("austres"), model="MMN", damped=True),
                         4)
    np.testing.assert_allclose(fc["mean"], [17702.72203982, 17743.21165103,
                               17782.98131653, 17822.04207076], rtol=1e-6)


def test_ets_short_series_and_point_forecasts():
    # seven observations: the AICc of the largest model divides by zero
    fit = pa.ets(np.array([17.2, 18.9, 16.4, 19.3, 17.8, 18.1, 17.4]))
    assert fit.method == "ETS(A,N,N)"
    assert math.isclose(fit.aicc, 26.53634657, rel_tol=1e-7)
    # ets(UKgas, "ANM" and "AAM", damped = FALSE, restrict = FALSE):
    # forecast(PI = FALSE)
    for model, mean in (("ANM", [1217.878569, 629.251540, 344.329380,
                                 783.658857, 1217.878569]),
                        ("AAM", [1249.135765, 650.798717, 361.796215,
                                 856.441161, 1342.569539])):
        fit = pa.ets(series("ukgas"), m=4, model=model, damped=False,
                     restrict=False)
        fc  = pa.forecast_ets(fit, 5)
        np.testing.assert_allclose(fc["mean"], mean, rtol=1e-6)
        assert np.isnan(fc["lower"]).all()
    # the period is reported without a season, too
    assert pa.ets(series("ukgas"), m=4, model="MAN").m == 4


def test_truncate_fits_the_last_observations():
    # auto.arima(lynx, approximation = TRUE, truncate = 60)
    fit = pa.auto_arima(series("lynx"), approximation=True, truncate=60)
    assert pa.arima_string(fit) == "ARIMA(2,0,2) with non-zero mean"
    assert math.isclose(fit.aicc, 997.28153291, rel_tol=1e-6)
    assert len(fit.residuals) == 60 and len(fit.x) == 114


def test_panel_as_rpanelauto():
    d   = pd.read_csv(DATA / "grunfeld3.csv")
    fit = pa.panelauto(d, "invest", ["company", "year"])
    tab = pa.as_data_frame(fit)
    assert tab["constant"].tolist() == [True, False, False]
    np.testing.assert_allclose(tab["loglik"], [-117.68239, -116.14031,
                                               -91.469776], atol=1e-5)
    fc = pa.panelauto_forecast(fit, 2)
    np.testing.assert_allclose(fc["mean"], [1548.2316, 1609.7632, 459.3,
                                            459.3, 189.6, 189.6], atol=1e-3)
    np.testing.assert_allclose(fc["lower"][:2], [1309.6214, 1272.3174],
                               atol=1e-3)
    assert fc["time"].tolist()[:2] == [1955.0, 1956.0]
    het = pa.panelauto_heterogeneity(fit)
    assert het["order"].tolist() == ["p", "d", "q", "P", "D", "Q"]


def test_panel_ets_and_reverse():
    d   = pd.read_csv(DATA / "grunfeld3.csv")
    ets = pa.panelauto(d, "invest", ["company", "year"], estimate=pa.ets)
    tab = pa.as_data_frame(ets)
    assert tab["error_type"].tolist() == ["M", "A", "A"]
    np.testing.assert_allclose(tab["aicc"], [254.63175, 254.16978, 202.2],
                               atol=1e-4)
    het = pa.panelauto_heterogeneity(ets)
    assert het["order"].tolist() == ["error_type", "trend", "damped",
                                     "season"]
    back = pa.panelauto_forecast(pa.panelauto(d, "invest",
                                              ["company", "year"],
                                              reverse=True), 2)
    assert back["time"].isna().all()
    np.testing.assert_allclose(back["mean"][:2], [256.0684, 194.5369],
                               atol=1e-3)


def test_on_error_warn_and_skip():
    d = pd.read_csv(DATA / "grunfeld3.csv")
    d.loc[d["company"] == 2, "invest"] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pa.panelauto(d, "invest", ["company", "year"], on_error="warn")
        assert res.models["variable=invest;company=2"]["error"] is not None
        res = pa.panelauto(d, "invest", ["company", "year"], on_error="skip")
        assert len(res.models) == 2
    with pytest.raises(Exception):
        pa.panelauto(d, "invest", ["company", "year"])


def test_input_checks():
    d = pd.read_csv(DATA / "grunfeld3.csv")
    with pytest.raises(pa.PanelAutoError):
        pa.panelauto(d, "nope", ["company", "year"])
    with pytest.raises(pa.PanelAutoError):
        pa.ets(series("air"), m=12, model="XYZ")
    with pytest.raises(pa.PanelAutoError):
        pa.auto_arima(series("air"), m=12, ic="hq")


def test_monthly_dates_as_r():
    # calendar months: no gap warning, forecasts as R (ts at frequency 12)
    air = series("air")
    m = pd.DataFrame({"id": np.repeat([1, 2], 48),
                      "month": np.tile(pd.date_range("2001-01-01",
                                                     periods=48, freq="MS"),
                                       2),
                      "y": np.r_[air[:48], air[48:96]]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = pa.panelauto(m, "y", ["id", "month"], frequency=12)
    fc = pa.panelauto_forecast(f, 2)
    assert list(fc["time"][:2]) == [pd.Timestamp("2005-01-01"),
                                    pd.Timestamp("2005-02-01")]
    np.testing.assert_allclose(fc["mean"], [199.7220, 206.0561, 312.0,
                                            305.0], atol=1e-3)


def test_groups_that_print_alike_are_kept_apart():
    # the groups 1 and "1" print alike but are distinct
    g = np.array([1] * 30 + ["1"] * 30, dtype=object)
    t = np.arange(30.0)
    d = pd.DataFrame({"g": g, "t": np.r_[t, t],
                      "y": np.r_[t + np.sin(t), 5 * np.cos(t)]})
    r = pa.panelauto(d, "y", ["g", "t"])
    assert list(r.models) == ["variable=y;g=1", "variable=y;g=1#2"]
    assert [type(m["group"]["g"]) for m in r.models.values()] == [int, str]


def test_edge_cases_as_r():
    # a negative Kalman gain gives NaN, not an infinite score (R: ldeaths)
    y = pd.read_csv(DATA / "ldeaths.csv").iloc[:, -1].to_numpy(float)
    f = pa.auto_arima(y, m=12, approximation=True)
    assert pa.arima_string(f) == "ARIMA(3,0,0)(2,1,0)[12] with drift"
    # a perfect fit has AICc -Inf and is selected, as in R
    e = pa.ets(np.arange(1, 37.0))
    assert e["method"] == "ETS(A,A,N)" and e["aicc"] == -math.inf
    np.testing.assert_allclose(pa.forecast_ets(e, 12)["mean"],
                               np.arange(37, 49.0))


def test_constant_and_short_series_as_r():
    # a constant or one-observation series is a perfect fit (R: loglik Inf,
    # aic = aicc = bic = -Inf); two and three observations divide by zero in
    # R's criteria, which gives Inf, not an error
    for x in ([5.0] * 10, [5.0]):
        f = pa.auto_arima(np.array(x))
        assert pa.arima_string(f) == "ARIMA(0,0,0) with non-zero mean"
        assert f["loglik"] == math.inf and f["sigma2"] == 0
        assert f["aic"] == f["aicc"] == f["bic"] == -math.inf
    f = pa.auto_arima(np.array([209.9, 355.3]))
    np.testing.assert_allclose([f["loglik"], f["aicc"], f["bic"]],
                               [-11.41056, 14.82112, 24.20741], atol=1e-5)
    f = pa.auto_arima(np.array([209.9, 355.3, 469.9]))
    assert f["aicc"] == math.inf
    np.testing.assert_allclose(f["loglik"], -18.25822, atol=1e-5)
    # a constant panel does not stop panelauto()
    d = pd.DataFrame({"id": [1] * 10 + [2] * 10, "t": list(range(10)) * 2,
                      "y": [1.0, 2.5, 1.8, 3.2, 2.9, 4.1, 3.7, 4.8, 4.3,
                            5.5] + [5.0] * 10})
    m = pa.as_data_frame(pa.panelauto(d, "y", ["id", "t"]))
    assert m["p"].tolist() == [1, 0] and m["d"].tolist() == [1, 0]
    np.testing.assert_allclose(m["aicc"].iloc[0], 5.351796, atol=1e-6)
    assert m["loglik"].iloc[1] == math.inf and m["aicc"].iloc[1] == -math.inf


def test_constant_differences_as_r():
    # a constant difference: drift and AICc/BIC -Inf as forecast::Arima();
    # NaN makes a series non-constant, as is.constant() in R
    f = pa.auto_arima(np.arange(1, 11.0))
    assert pa.arima_string(f) == "ARIMA(0,1,0) with drift"
    assert f["aicc"] == f["bic"] == -math.inf
    np.testing.assert_allclose(pa.forecast_arima(f, 2)["mean"], [11, 12])
    f = pa.auto_arima(np.array([2, 4, np.nan, 8, 10, 12, 14.0]))
    assert pa.arima_string(f) == "ARIMA(0,1,0)"
    np.testing.assert_allclose([f["loglik"], f["aicc"], f["bic"]],
                               [-11.36280605, 26.05894544, 24.33505001],
                               atol=1e-6)


NS = [10.2, 9.8, 10.5, 9.9, 10.1, 9.7, 10.4, 10.0, 9.6, 10.3, 9.9, 10.2, 9.8,
      10.1, 10.4, 9.7, 10.0, 10.3, 9.9, 10.1]
SE = [160.1, 129.7, 84.8, 120.1, 160.1, 124.9, 84.8, 116.9, 169.7, 140.9,
      89.7, 123.3, 187.5, 144.1, 92.9, 120.1, 176.1, 147.3, 94.4, 132.9]


def test_missing_values_in_seasonal_tests_as_r():
    # na.interp() and the robust STL of R (forecast 9.1.0)
    from panelauto.unitroot import na_interp, _stl
    x = np.array(SE); x[[0, 19]] = np.nan
    assert np.allclose(na_interp(x, 4)[[0, 19]],
                       [160.817981583907, 124.820463831156], atol=1e-9)
    s, t, w = _stl(np.array(SE), 4, robust=True)
    assert np.allclose(s[:4], [40.5435717168755, 10.1974598172874,
                               -41.1535843306477, -9.57311534966658])
    assert np.allclose(w[:7], [0.999852927250893, 0.999722885547083, 0, 0,
                               1, 0, 0.789925732673086])
    ns7 = np.array(NS); ns7[6] = np.nan
    se7 = np.array(SE); se7[6] = np.nan
    assert abs(pa.seasonal_strength(ns7, 4) - 0.182926605868313) < 1e-10
    assert abs(pa.seasonal_strength(se7, 4) - 0.989058896205654) < 1e-10
    assert pa.nsdiffs(ns7, 4) == 0 and pa.nsdiffs(se7, 4) == 1
    f = pa.auto_arima(ns7, m=4)
    assert pa.arima_string(f) == "ARIMA(1,0,0) with non-zero mean"
    assert abs(f["aicc"] - 1.6305270598387) < 1e-8
    f = pa.auto_arima(se7, m=4)
    assert f["arma"] == [0, 0, 1, 0, 4, 0, 1]
    assert abs(f["aicc"] - 108.216904478677) < 1e-8


def test_constant_series_forecast_and_period_as_r():
    for allowmean in (False, True):
        fc = pa.forecast_arima(pa.auto_arima(np.full(10, 5.0),
                                             allowmean=allowmean), 2)
        assert np.all(fc["mean"] == 5) and np.all(fc["lower"] == 5)          \
            and np.all(fc["upper"] == 5)
    f  = pa.auto_arima(np.tile([10, 20, 15, 25.0], 6), m=4)
    fc = pa.forecast_arima(f, 2)
    assert abs(f["sigma2"] - 6.74999325000675e-05) < 1e-15
    assert np.allclose(fc["lower"][:, 1], [9.98389726075791,
                                           19.9838972607579])
    f  = pa.auto_arima(np.arange(1, 13.0) ** 2)
    assert abs(f["sigma2"] - 4.00000289994008) < 1e-10
    f  = pa.auto_arima(np.array(NS), m=4)
    assert f["arma"] == [2, 0, 0, 0, 4, 0, 0]
    assert abs(f["aicc"] + 0.428181995154707) < 1e-8


def test_seasonal_test_guards_as_r():
    # R: seas.heuristic() fails for length <= 2m (stl()) and na.interp()
    # needs two observed values; nsdiffs() then uses no difference, and
    # a NaN strength (a series of zeros) gives no difference either
    x = [160.1, 129.7, 84.8, 120.1, 160.1, 124.9, 84.8, 116.9]
    with pytest.raises(ValueError):
        pa.seasonal_strength(x, 4)
    with pytest.warns(RuntimeWarning):
        assert pa.nsdiffs(x, 4) == 0
    assert pa.nsdiffs(x + [169.7], 4) == 1
    y = np.array([np.nan, 5.0] + [np.nan] * 8)
    with pytest.raises(ValueError):
        pa.na_interp(y, 4)
    with pytest.warns(RuntimeWarning):
        assert pa.nsdiffs(y, 4) == 0
    z = np.zeros(16)
    z[6] = np.nan
    assert math.isnan(pa.seasonal_strength(z, 4))
    assert pa.nsdiffs(z, 4) == 0
    q = pd.date_range("2000-01-01", periods=16, freq="QS")
    d = pd.DataFrame({"id": 1, "qtr": q[[i for i in range(16) if i != 6]],
                      "y": 0.0})
    r = pa.as_data_frame(pa.panelauto(d, "y", ["id", "qtr"], frequency=4,
                                      gaps="fill"))
    assert r[["p", "d", "q", "P", "D", "Q", "period"]].iloc[0].tolist() == \
        [0, 0, 0, 0, 0, 0, 4]


def test_zero_innovations_in_the_likelihood_as_r():
    # a trial step with no finite innovation gives 0/0 = NaN, as in R, and
    # the optimizer backtracks (it raised ZeroDivisionError)
    f = pa.auto_arima(np.array([66.9, 35.9, 67.7, 36.1, 69.1]), m=2)
    assert pa.arima_string(f) == "ARIMA(1,0,0)(0,1,0)[2] with drift"
    assert abs(f["aicc"] - (-15.7508166099)) < 1e-6
    assert abs(f["loglik"] - (-1.1245916950)) < 1e-6


def test_bulk_search_keeps_the_period_as_r():
    # with stepwise=False, a non-seasonal winner keeps the period of the
    # series, as R (it was reset to 1)
    ns = np.array([10.2, 9.8, 10.5, 9.9, 10.1, 9.7, 10.4, 10.0, 9.6, 10.3,
                   9.9, 10.2, 9.8, 10.1, 10.4, 9.7, 10.0, 10.3, 9.9, 10.1])
    for m in (4, 12):
        f = pa.auto_arima(ns, m=m, stepwise=False)
        assert list(f["arma"]) == [2, 0, 0, 0, m, 0, 0]
        assert abs(f["aicc"] - (-0.4281819952)) < 1e-8


INC = pd.read_csv(DATA / "incomplete.csv", dtype={"model": str})


@pytest.mark.parametrize("row", INC.to_dict("records"), ids=INC["id"].tolist())
def test_missing_constant_and_short_series_as_r(row):
    # auto.arima() and ets() of forecast 9.1.0, six steps, 95% intervals
    y = np.array(row["y"].split(), dtype=float)
    m = int(row["m"])
    if row["cmd"] == "ets":
        mod = row["model"] if isinstance(row["model"], str) else None
        fit = pa.ets(y, m=m, model=mod)
        fc  = pa.forecast_ets(fit, 6, 95)
        assert fit["method"] == row["best"]
    else:
        x   = (np.array(row["x"].split(), dtype=float)
               if isinstance(row["x"], str) else None)
        fit = pa.auto_arima(y, m=m, xreg=None if x is None else x[:len(y)])
        fc  = pa.forecast_arima(fit, 6, 95,
                                xreg=None if x is None else x[len(y):])
        a   = fit["arma"]
        assert ",".join(str(a[i]) for i in (0, 5, 1, 2, 6, 3)) == row["best"]
    if math.isnan(row["aicc"]):
        assert not math.isfinite(fit["aicc"])
    else:
        assert math.isclose(fit["aicc"], row["aicc"], rel_tol=1e-6)
    mean, up = np.ravel(fc["mean"]), np.ravel(fc["upper"])
    np.testing.assert_allclose(mean[[0, 5]], [row["f1"], row["f6"]],
                               rtol=2e-5)
    np.testing.assert_allclose(up[[0, 5]], [row["u1"], row["u6"]], rtol=2e-5)


def test_exact_seasonal_series_has_intervals():
    # variances of 0 must not become negative by rounding
    y = np.array([50 + 10 * np.sin(2 * np.pi * t / 4) for t in range(1, 33)])
    y[[6, 14]] = np.nan
    fit = pa.ets(y, m=4, model="MNA")
    fc  = pa.forecast_ets(fit, 8, 95)
    assert np.isfinite(fc["lower"]).all() and np.isfinite(fc["upper"]).all()


def test_mean_of_equal_values_is_exact():
    # as R's mean(): the residuals of a constant series are exactly 0
    fit = pa.auto_arima(np.full(30, 1e-6), m=1)
    assert fit["sigma2"] == 0 and fit["aicc"] == -math.inf


def test_exact_long_seasonal_series_has_no_model():
    # the offset of the approximation is NaN: auto.arima() stops, too
    y = np.tile([1.0, 4.0, 2.0, 8.0], 60)
    y[[8, 19]] = np.nan
    with pytest.raises(pa.PanelAutoError):
        pa.auto_arima(y, m=4)
