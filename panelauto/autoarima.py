import math
import warnings
import numpy        as np
import scipy.stats  as stats
from .arima    import arima, arima_string, kalman_forecast, ArimaFit, _lm, _rlog, _rdiv, \
                      _polyroot, _diff
from .unitroot import is_constant, ndiffs, nsdiffs, _rmean
from .errors   import PanelAutoError

# auto.arima() of the R package forecast (9.1.0, R/newarima2.R and R/arima.R):
# the Hyndman-Khandakar (2008) algorithm with its default arguments.


def _ic_of(fit: dict, ic: str) -> float:
    return {"bic": fit["bic"], "aic": fit["aic"], "aicc": fit["aicc"]}[ic]


def myarima(x: np.ndarray, order=(0, 0, 0), seasonal=(0, 0, 0), m: int = 1,
            constant: bool = True, ic: str = "aic", trace: bool = False,
            approximation: bool = False, offset: float = 0.0,
            xreg: np.ndarray | None = None, xreg_names: list | None = None,
            method: str | None = None) -> ArimaFit:
    """
    forecast's myarima(): one model with a drift (d + D = 1) or a mean
    (d + D = 0), its information criteria and the checks of its roots and
    coefficient variances; `ic` is Inf for a failed or rejected model.
    """
    x       = np.asarray(x, dtype=float)
    missing = np.isnan(x)
    idx     = np.nonzero(~missing)[0]
    n       = int(np.sum(~missing[idx[0]:idx[-1] + 1]))
    use_season = sum(seasonal) > 0 and m > 0
    diffs   = order[1] + seasonal[1]
    if method is None:
        method = "CSS" if approximation else "CSS-ML"
    xr, names = xreg, xreg_names
    if diffs == 1 and constant:
        drift = np.arange(1, len(x) + 1, dtype=float).reshape(-1, 1)
        xr    = drift if xreg is None else np.column_stack((drift, xreg))
        names = ["drift"] + (list(xreg_names) if xreg_names is not None
                             else ([] if xreg is None else
                                   [f"xreg{i + 1}" for i in
                                    range(np.shape(xreg)[1])]))
        include_mean = True
    else:
        include_mean = constant
    try:
        with warnings.catch_warnings():          # suppressWarnings() as in R
            warnings.simplefilter("ignore")
            fit = arima(x, order, seasonal if use_season else (0, 0, 0),
                        m if use_season else 1, xreg=xr,
                        include_mean=include_mean, method=method,
                        xreg_names=names)
    except Exception:
        if trace:
            print(" " + _label(order, seasonal, m, use_season, constant)
                  + " : Inf")
        return ArimaFit(ic=math.inf)
    nstar = n - order[1] - seasonal[1] * m
    npar  = int(fit["mask"].sum()) + 1
    if method == "CSS":
        fit["aic"] = offset + nstar * _rlog(fit["sigma2"]) + 2 * npar
    if not math.isnan(fit["aic"]):
        fit["bic"]  = fit["aic"] + npar * (_rlog(nstar) - 2)
        fit["aicc"] = fit["aic"] + _rdiv(2 * npar * (npar + 1),            \
                                            nstar - npar - 1)
        fit["ic"]   = _ic_of(fit, ic)
    else:
        fit["aic"] = fit["bic"] = fit["aicc"] = fit["ic"] = math.inf
    # unbiased residual variance
    fit["sigma2"] = _rdiv(float(np.nansum(fit["residuals"] ** 2)),          \
                          nstar - npar + 1)
    minroot = 2.0
    if order[0] + seasonal[0] > 0:
        testvec = fit["model"]["phi"]
        k = np.nonzero(np.abs(testvec) > 1e-8)[0]
        if k.size:
            roots   = _polyroot(np.concatenate(([1.0],
                                                -testvec[:k.max() + 1])))
            minroot = min(minroot, float(np.min(np.abs(roots))))
    if order[2] + seasonal[2] > 0 and fit["ic"] < math.inf:
        testvec = fit["model"]["theta"]
        k = np.nonzero(np.abs(testvec) > 1e-8)[0]
        if k.size:
            roots   = _polyroot(np.concatenate(([1.0],
                                                testvec[:k.max() + 1])))
            minroot = min(minroot, float(np.min(np.abs(roots))))
    # checkarima(): a NaN standard error
    with np.errstate(invalid="ignore"):
        bad = np.any(np.isnan(np.sqrt(np.diag(fit["var_coef"]))))            \
              if np.size(fit["var_coef"]) else False
    if minroot < 1 + 1e-2 or bad:
        fit["ic"] = math.inf
    fit["xreg"]       = xr
    fit["xreg_names"] = names
    fit["constant"]   = bool(constant)
    if trace:
        print(f" {arima_string(fit, padding=True)} : {_fmt(fit['ic'])}")
    return fit


def _fmt(v: float) -> str:
    # R's cat(): 7 significant digits, Inf for a rejected model
    return "Inf" if v == math.inf else f"{v:.7g}"


def _label(order, seasonal, m, use_season, constant) -> str:
    s = f"ARIMA({order[0]},{order[1]},{order[2]})"
    if use_season:
        s += f"({seasonal[0]},{seasonal[1]},{seasonal[2]})[{m}]"
    if constant and order[1] + seasonal[1] == 0:
        s += " with non-zero mean"
    elif constant and order[1] + seasonal[1] == 1:
        s += " with drift        "
    elif not constant and order[1] + seasonal[1] == 0:
        s += " with zero mean    "
    else:
        s += "                   "
    return s


def _newmodel(p, d, q, P, D, Q, constant, results) -> bool:
    for row in results:
        if all(int(a) == int(b) for a, b in
               zip((p, d, q, P, D, Q, constant), row[:7])):
            return False
    return True


def search_arima(x, d, D, m, max_p, max_q, max_P, max_Q, max_order, ic,
                 trace, approximation, xreg, xreg_names, offset, allowdrift,
                 allowmean, method=None) -> ArimaFit:
    """forecast's search.arima(): the non-stepwise (bulk) search."""
    allowdrift = allowdrift and (d + D) == 1
    allowmean  = allowmean and (d + D) == 0
    maxK       = int(allowdrift or allowmean)
    best_ic, bestfit, constant = math.inf, None, False
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            for P in range(max_P + 1):
                for Q in range(max_Q + 1):
                    for K in range(maxK + 1):
                        if p + q + P + Q > max_order:
                            continue
                        fit = myarima(x, (p, d, q), (P, D, Q), m, K == 1, ic,
                                      trace, approximation, offset, xreg,
                                      xreg_names, method)
                        if fit["ic"] < best_ic:
                            best_ic, bestfit, constant = fit["ic"], fit, K == 1
    if bestfit is None:
        raise PanelAutoError("No ARIMA model able to be estimated")
    if approximation:
        if trace:
            print("\n Now re-fitting the best model(s) without "
                  "approximations...")
        a = bestfit["arma"]
        newbest = myarima(x, (a[0], a[5], a[1]), (a[2], a[6], a[3]), m,
                          constant, ic, False, False, 0.0, xreg, xreg_names,
                          method)
        if newbest["ic"] == math.inf:
            bestfit = search_arima(x, d, D, m, max_p, max_q, max_P, max_Q,
                                   max_order, ic, trace, False, xreg,
                                   xreg_names, offset, allowdrift, allowmean,
                                   method)
            bestfit["ic"] = _ic_of(bestfit, ic)
        else:
            bestfit = newbest
    return bestfit


def auto_arima(y, m: int = 1, d: int | None = None, D: int | None = None,
               max_p: int = 5, max_q: int = 5, max_P: int = 2,
               max_Q: int = 2, max_order: int = 5, max_d: int = 2,
               max_D: int = 1, start_p: int = 2, start_q: int = 2,
               start_P: int = 1, start_Q: int = 1, stationary: bool = False,
               seasonal: bool = True, ic: str = "aicc",
               stepwise: bool = True, nmodels: int = 94, trace: bool = False,
               approximation: bool | None = None, method: str | None = None,
               truncate: int | None = None, xreg: np.ndarray | None = None,
               xreg_names: list | None = None, allowdrift: bool = True,
               allowmean: bool = True) -> ArimaFit:
    """
    Find the best ARIMA model of a time series, as auto.arima() of the R
    package forecast (Hyndman and Khandakar, 2008) with its default tests:
    nsdiffs(test = "seas") for D and ndiffs(test = "kpss") for d.

    Parameters
    ----------
    y : array_like
        The time series (missing values as NaN).
    m : int
        The seasonal period (R's frequency()); 1 for non-seasonal data.
    d, D : int, optional
        Fixed orders of differencing; estimated if None.
    max_p, max_q, max_P, max_Q, max_order, max_d, max_D : int
        Limits of the orders.
    start_p, start_q, start_P, start_Q : int
        Orders of the first model of the stepwise search.
    stationary, seasonal : bool
        Restrict to stationary or to non-seasonal models.
    ic : {"aicc", "aic", "bic"}
        Selection criterion.
    stepwise : bool
        Stepwise search (True) or a search of all models (False).
    nmodels : int
        Maximum number of models of the stepwise search.
    trace : bool
        Print every model and its criterion.
    approximation : bool, optional
        Select with CSS and refit by ML; by default if n > 150 or m > 12.
    method : str, optional
        Fitting method of all models ("CSS-ML", "ML" or "CSS").
    truncate : int, optional
        With the approximation, use only the last `truncate` observations.
    xreg : ndarray, optional
        Regressors (regression with ARIMA errors).
    xreg_names : list of str, optional
        Names of the regressors.
    allowdrift, allowmean : bool
        Allow a drift (d + D = 1) or a mean (d + D = 0).

    Returns
    -------
    ArimaFit
        The best model, with `aic`, `aicc`, `bic`, `x`, `xreg` and `fitted`.
    """
    if ic not in ("aicc", "aic", "bic"):
        raise PanelAutoError("ic must be 'aicc', 'aic' or 'bic'")
    x      = np.asarray(y, dtype=float).ravel().copy()
    missing = np.isnan(x)
    if missing.all():
        raise PanelAutoError("All data are missing")
    first  = int(np.nonzero(~missing)[0][0])
    last   = int(np.nonzero(~missing)[0][-1])
    serieslength = int(np.sum(~missing[first:last + 1]))
    if xreg is not None:
        xreg = np.asarray(xreg, dtype=float).reshape(len(x), -1)[first:]
        if xreg_names is None:
            xreg_names = ["xreg"] if xreg.shape[1] == 1 else                  \
                         [f"xreg{i + 1}" for i in range(xreg.shape[1])]
    x      = x[first:]
    orig_x = x.copy()                  # without the leading missing values
    if approximation is None:
        approximation = len(x) > 150 or m > 12
    freq = 1 if m < 1 else int(round(m))          # R's frequency(x)
    if is_constant(x):
        if allowmean:
            fit = arima(x, (0, 0, 0), fixed=np.array([_rmean(x)]))
        else:
            fit = arima(x, (0, 0, 0), include_mean=False)
        _arima_criteria(fit)
        fit.update(x=orig_x, constant=True, xreg=None, m=1, ic_name=ic)
        # forecast.Arima() repeats the first value of such a series
        fit["constant_series"] = True
        _finish(fit, x, freq)
        return fit
    m = 1 if not seasonal else m
    m = 1 if m < 1 else int(round(m))
    max_p = min(max_p, serieslength // 3)
    max_q = min(max_q, serieslength // 3)
    max_P = min(max_P, int(serieslength / 3 / m))
    max_Q = min(max_Q, int(serieslength / 3 / m))
    if serieslength <= 3:
        ic = "aic"
    # regression on xreg, for the choice of the differences
    xregg = None
    xx    = x.copy()
    if xreg is not None:
        cols = [j for j in range(xreg.shape[1]) if not is_constant(xreg[:, j])]
        if cols:
            xregg = xreg[:, cols]
            Xc    = np.column_stack((np.ones(len(x)), xregg))
            ok    = ~np.isnan(Xc).any(axis=1)
            sv    = np.linalg.svd(Xc[ok], compute_uv=False)
            if sv.min() / sv.sum() < np.finfo(float).eps:
                raise PanelAutoError("xreg is rank deficient")
            j = ~np.isnan(x) & ~np.isnan(xregg).any(axis=1)
            coef, _, _ = _lm(x[j], Xc[j])
            xx[j] = x[j] - Xc[j] @ np.nan_to_num(coef)
    if stationary:
        d = D = 0
    if m == 1:
        D = 0
        max_P = max_Q = 0
    elif D is None and len(xx) <= 2 * m:
        D = 0
    elif D is None:
        D = nsdiffs(xx, m, max_D)
        if D > 0 and xregg is not None:
            dxr = _diff(xregg, m, D)
            if any(is_constant(dxr[:, j]) for j in range(dxr.shape[1])):
                D -= 1
        if D > 0 and np.isnan(_diff(xx, m, D)).all():
            D -= 1
    dx = _diff(xx, m, D) if D > 0 else xx
    diffxreg = None
    if xregg is not None:
        diffxreg = _diff(xregg, m, D) if D > 0 else xregg
    if d is None:
        d = ndiffs(dx, max_d=max_d)
        if d > 0 and diffxreg is not None:
            dxr = _diff(diffxreg, 1, d)
            if any(is_constant(dxr[:, j]) for j in range(dxr.shape[1])):
                d -= 1
        if d > 0 and np.isnan(_diff(dx, 1, d)).all():
            d -= 1
    if d > 0:
        dx = _diff(dx, 1, d)
    if len(dx) == 0:
        raise PanelAutoError("Not enough data to proceed")
    if is_constant(dx):
        if xreg is None:
            if D > 0 and d == 0:
                fit = arima(x, (0, d, 0), (0, D, 0), m, xreg=np.arange(
                    1, len(x) + 1, dtype=float).reshape(-1, 1),
                    fixed=np.array([_rmean(dx / m)]),
                    xreg_names=["drift"], method=method or "CSS-ML")
            elif D > 0 and d > 0:
                fit = arima(x, (0, d, 0), (0, D, 0), m,
                            method=method or "CSS-ML")
            elif d == 2:
                fit = arima(x, (0, d, 0), method=method or "CSS-ML")
            elif d < 2:
                fit = arima(x, (0, d, 0), xreg=np.arange(
                    1, len(x) + 1, dtype=float).reshape(-1, 1)
                    if d == 1 else None,
                    fixed=np.array([_rmean(dx)]),
                    xreg_names=["drift"] if d == 1 else None,
                    method=method or "CSS-ML")
            else:
                raise PanelAutoError("Data follow a simple polynomial and "
                                     "are not suitable for ARIMA modeling.")
        else:
            fit = arima(x, (0, d, 0), (0, D, 0) if D > 0 else (0, 0, 0), m,
                        xreg=xreg, xreg_names=xreg_names,
                        method=method or "CSS-ML")
        if xreg is None and (D > 0 and d == 0 or D == 0 and d == 1):
            fit["xreg"] = np.arange(1, len(x) + 1, dtype=float).reshape(-1, 1)
            fit["xreg_names"] = ["drift"]
        elif xreg is not None:
            fit["xreg"], fit["xreg_names"] = xreg, xreg_names
        _arima_criteria(fit)
        fit.update(x=orig_x, m=m, ic_name=ic)
        _finish(fit, x, freq)
        return fit
    if m > 1:
        if max_P > 0:
            max_p = min(max_p, m - 1)
        if max_Q > 0:
            max_q = min(max_q, m - 1)
    # constant offset of the AIC of CSS fits (white noise model)
    if approximation:
        # as R: all models are then fitted to the truncated series
        if truncate is not None and len(x) > truncate:
            x = x[-truncate:]
            if xreg is not None:
                xreg = xreg[-truncate:]
        try:
            fit = arima(x, (0, d, 0), (0, D, 0) if D > 0 else (0, 0, 0),
                        m if D > 0 else 1, xreg=xreg, xreg_names=xreg_names)
            offset = -2 * fit["loglik"] - serieslength * _rlog(
                fit["sigma2"])        # NaN for an exact fit, as in R
        except Exception:
            offset = 0.0
    else:
        offset = 0.0
    allowdrift = allowdrift and (d + D) == 1
    allowmean  = allowmean and (d + D) == 0
    constant   = allowdrift or allowmean
    if approximation and trace:
        print("\n Fitting models using approximations to speed things up...")
    if not stepwise:
        bestfit = search_arima(x, d, D, m, max_p, max_q, max_P, max_Q,
                               max_order, ic, trace, approximation, xreg,
                               xreg_names, offset, allowdrift, allowmean,
                               method)
        bestfit.update(x=orig_x, m=m, ic_name=ic)
        _finish(bestfit, x, freq)
        if trace:
            print(f"\n Best model: {arima_string(bestfit, padding=True)}\n")
        return bestfit
    if len(x) < 10:
        start_p, start_q = min(start_p, 1), min(start_q, 1)
        start_P = start_Q = 0
    p = start_p = min(start_p, max_p)
    q = start_q = min(start_q, max_q)
    P = start_P = min(start_P, max_P)
    Q = start_Q = min(start_Q, max_Q)
    results = []

    def fitm(pp, qq, PP, QQ, cc):
        return myarima(x, (pp, d, qq), (PP, D, QQ), m, cc, ic, trace,
                       approximation, offset, xreg, xreg_names, method)

    bestfit = fitm(p, q, P, Q, constant)
    results.append((p, d, q, P, D, Q, constant, bestfit["ic"]))
    fit = fitm(0, 0, 0, 0, constant)
    results.append((0, d, 0, 0, D, 0, constant, fit["ic"]))
    if fit["ic"] < bestfit["ic"]:
        bestfit = fit
        p = q = P = Q = 0
    k = 2
    if max_p > 0 or max_P > 0:
        pp, PP = int(max_p > 0), int(m > 1 and max_P > 0)
        fit = fitm(pp, 0, PP, 0, constant)
        results.append((pp, d, 0, PP, D, 0, constant, fit["ic"]))
        if fit["ic"] < bestfit["ic"]:
            bestfit = fit
            p, P, q, Q = pp, PP, 0, 0
        k += 1
    if max_q > 0 or max_Q > 0:
        qq, QQ = int(max_q > 0), int(m > 1 and max_Q > 0)
        fit = fitm(0, qq, 0, QQ, constant)
        results.append((0, d, qq, 0, D, QQ, constant, fit["ic"]))
        if fit["ic"] < bestfit["ic"]:
            bestfit = fit
            p, P, Q, q = 0, 0, QQ, qq
        k += 1
    if constant:
        fit = fitm(0, 0, 0, 0, False)
        results.append((0, d, 0, 0, D, 0, False, fit["ic"]))
        if fit["ic"] < bestfit["ic"]:
            # as R since forecast 9.1.0: the search goes on without a constant
            bestfit = fit
            p = q = P = Q = 0
            constant = False
        k += 1
    # the neighbors in the order of auto.arima(): (dp, dq, dP, dQ)
    moves = [(0, 0, -1, 0), (0, 0, 0, -1), (0, 0, 1, 0), (0, 0, 0, 1),
             (0, 0, -1, -1), (0, 0, -1, 1), (0, 0, 1, -1), (0, 0, 1, 1),
             (-1, 0, 0, 0), (0, -1, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0),
             (-1, -1, 0, 0), (-1, 1, 0, 0), (1, -1, 0, 0), (1, 1, 0, 0)]
    startk = 0
    while startk < k and k < nmodels:
        startk   = k
        improved = False
        for dp, dq, dP, dQ in moves:
            pp, qq, PP, QQ = p + dp, q + dq, P + dP, Q + dQ
            if pp < 0 or qq < 0 or PP < 0 or QQ < 0 or pp > max_p or        \
               qq > max_q or PP > max_P or QQ > max_Q:
                continue
            if not _newmodel(pp, d, qq, PP, D, QQ, constant, results):
                continue
            k += 1
            if k > nmodels:
                improved = True                  # R's `next`
                break
            fit = fitm(pp, qq, PP, QQ, constant)
            results.append((pp, d, qq, PP, D, QQ, constant, fit["ic"]))
            if fit["ic"] < bestfit["ic"]:
                bestfit = fit
                p, q, P, Q = pp, qq, PP, QQ
                improved = True
                break
        if improved:
            continue
        if allowdrift or allowmean:
            if _newmodel(p, d, q, P, D, Q, not constant, results):
                k += 1
                if k > nmodels:
                    continue
                fit = fitm(p, q, P, Q, not constant)
                results.append((p, d, q, P, D, Q, not constant, fit["ic"]))
                if fit["ic"] < bestfit["ic"]:
                    bestfit  = fit
                    constant = not constant
    if k > nmodels:
        warnings.warn("Stepwise search was stopped early due to reaching the "
                      f"model number limit: `nmodels = {nmodels}`")
    # refit by ML if the criteria were approximated
    if approximation and bestfit.get("arma") is not None:
        if trace:
            print("\n Now re-fitting the best model(s) without "
                  "approximations...")
        icorder = sorted(range(len(results)),
                         key=lambda i: (results[i][7], i))
        for i in icorder:
            r   = results[i]
            fit = myarima(x, (r[0], d, r[2]), (r[3], D, r[5]), m,
                          bool(r[6]), ic, trace, False, 0.0, xreg,
                          xreg_names, method)
            if fit["ic"] < math.inf:
                bestfit = fit
                break
    if bestfit["ic"] == math.inf and method != "CSS":
        raise PanelAutoError("No suitable ARIMA model found")
    bestfit.update(x=orig_x, m=m, ic_name=ic)
    _finish(bestfit, x, freq)
    if trace:
        print(f"\n Best model: {arima_string(bestfit, padding=True)}\n")
    return bestfit


def _arima_criteria(fit: ArimaFit) -> None:
    # the AICc and BIC of forecast::Arima(), which auto.arima() returns for a
    # constant series or differences
    res  = np.asarray(fit["residuals"], dtype=float)
    ok   = np.nonzero(~np.isnan(res))[0]
    n    = int(np.sum(~np.isnan(res[ok[0]:ok[-1] + 1]))) if ok.size else 0
    arma = fit["arma"]
    nstar = n - arma[5] - arma[6] * arma[4]
    npar  = int(np.sum(fit["mask"])) + 1
    fit["aicc"] = fit["aic"] + 2 * npar * (_rdiv(nstar, nstar - npar - 1) - 1)
    fit["bic"]  = fit["aic"] + npar * (_rlog(nstar) - 2)
    # Arima() adjusts the residual variance to be unbiased
    fit["sigma2"] = _rdiv(float(np.nansum(res ** 2)), nstar - npar + 1)


def _finish(fit: ArimaFit, x: np.ndarray, freq: int = 1) -> None:
    # fitted values: x - residuals (fitted.Arima() with h = 1)
    res = np.asarray(fit.get("residuals"), dtype=float)
    fit["fitted"] = x - res if res.size == x.size else None
    fit.pop("ic", None)
    # stats::arima() takes the period of a non-seasonal model from the
    # frequency of the series, as R's auto.arima() reports it
    a = fit.get("arma")
    if a is not None and a[2] == a[3] == a[6] == 0:
        fit["arma"] = list(a[:4]) + [freq] + list(a[5:])


def forecast_arima(fit: dict, h: int = 10, level=(80, 95),
                   xreg: np.ndarray | None = None) -> dict:
    """
    forecast.Arima(): point forecasts and prediction intervals of a fitted
    ARIMA model (predict.Arima() with KalmanForecast()).

    Returns
    -------
    dict with `mean`, `se`, `lower` and `upper` (h x len(level)) and
    `level`.
    """
    arma  = fit["arma"]
    coef  = np.asarray(fit["coef"], dtype=float)
    names = fit["coef_names"]
    narma = sum(arma[:4])
    n     = len(fit["residuals"])
    newx  = None
    if len(coef) > narma:
        cols = []
        if names[narma] == "intercept":
            cols.append(np.ones(h))
        if "drift" in names:
            cols.append(np.arange(n + 1, n + h + 1, dtype=float))
        if xreg is not None:
            cols.extend(np.asarray(xreg, dtype=float).reshape(h, -1).T)
        newx = np.column_stack(cols)
        xm   = newx @ coef[narma:]
    else:
        xm = 0.0
    fc, var = kalman_forecast(h, fit["model"])
    mean = fc + xm
    se   = np.sqrt(var * fit["sigma2"])
    if fit.get("constant_series"):
        # forecast.Arima(): the first value of a constant series, without
        # uncertainty
        x0   = np.asarray(fit["x"], dtype=float).ravel()[0]
        mean = np.full(h, x0)
        se   = np.zeros(h)
    level = np.atleast_1d(np.asarray(level, dtype=float))
    z     = stats.norm.ppf(0.5 + level / 200)
    lower = mean[:, None] - np.outer(se, z)
    upper = mean[:, None] + np.outer(se, z)
    return dict(mean=mean, se=se, lower=lower, upper=upper, level=level)
