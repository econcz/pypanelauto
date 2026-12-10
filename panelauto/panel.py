import inspect
import math
import pickle
import warnings
import numpy       as np
import pandas      as pd
import scipy.stats as stats
from .autoarima import auto_arima, forecast_arima
from .arima     import ArimaFit
from .ets       import EtsFit, forecast_ets
from .errors    import PanelAutoError

# panelauto() of the R package rpanelauto (1.2.0) and Stata's xtarimau /
# xtetsu: an automatic estimator applied to every time series of a panel,
# one table of the selected models, the dispersion of their orders or
# components, and forecasts of all series.

ETS_COLUMNS = ["error_type", "trend", "damped", "season", "m", "alpha",
               "beta", "gamma", "phi", "sigma2"]


class PanelAutoResult(dict):
    """
    The result of `panelauto()`: `data` (the transformed data) and `models`
    (one record per series: `variable`, `group`, `model`, `error`), with
    the attributes of the panel in `info`.
    """
    __getattr__ = dict.get

    def __repr__(self) -> str:
        info   = self["info"]
        failed = sum(r["error"] is not None for r in self["models"].values())
        text   = (f"panelauto: {len(self['models'])} model(s) in "
                  f"{info['groups']} group(s) along '{info['time_dimension']}'"
                  + (" (in reverse time order)" if info["reverse"] else ""))
        if failed:
            text += f"\n  failed estimations: {failed}"
        return text + "\n  use summary() for the best models and "            \
                      "panelauto_forecast() for forecasts"


def _accepts(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == p.VAR_KEYWORD
                                 for p in params.values())


def _time_positions(t: pd.Series, time_step, frequency: int = 1):
    # positions of the time values on a grid of whole steps (1-based), the
    # step, and whether the series is irregular or off the grid; datetimes
    # at a calendar frequency (1, 4, 12) are counted in calendar years,
    # quarters or months, as R's ts does (the step is then "<k>M", k months)
    if pd.api.types.is_datetime64_any_dtype(t) and time_step is None and     \
       frequency in (1, 4, 12):
        months = 12 // frequency
        tt     = pd.DatetimeIndex(t)
        idx    = (tt.year.to_numpy() * 12 + tt.month.to_numpy() - 1) // months
        if len(set(idx)) == len(idx):
            irregular = bool(np.any(np.diff(idx) != 1))
            return idx - idx[0] + 1, f"{months}M", irregular, False
    if pd.api.types.is_datetime64_any_dtype(t):
        v = t.astype("int64").to_numpy(dtype=float)
    else:
        v = pd.to_numeric(t).to_numpy(dtype=float)
    if len(v) == 1:
        return np.array([1]), (time_step or 1), False, False
    step = float(time_step) if time_step else float(np.min(np.diff(v)))
    if step <= 0:
        raise PanelAutoError("time values must be increasing")
    idx  = (v - v[0]) / step
    off  = bool(np.any(np.abs(idx - np.round(idx)) > 1e-8))
    irregular = bool(np.any(np.abs(np.diff(idx) - 1) > 1e-8)) or off
    return np.round(idx).astype(int) + 1, step, irregular, off


def panelauto(data: pd.DataFrame, vars, dimensions, estimate=None,
              frequency: int = 1, preestimation=None, postestimation=None,
              gaps: str = "warn", time_step=None, on_error: str = "stop",
              reverse: bool = False, progress: bool = False,
              keep_models: bool = True,
              save: str | None = None, **kwargs) -> PanelAutoResult:
    """
    Apply an automatic estimator to every time series of a panel.

    Parameters
    ----------
    data : pandas.DataFrame
        Data in long format.
    vars : str or list of str
        Variables to model.
    dimensions : str or list of str
        Grouping dimensions followed by the time dimension (the last one).
    estimate : callable, optional
        Estimation function of a series (a NumPy array); by default
        `auto_arima`. Use `ets` for exponential smoothing. If it has a
        parameter `m`, the `frequency` is passed to it.
    frequency : int
        The seasonal period of the series (R's frequency()).
    preestimation : callable, optional
        A function of the data of a group, returning the transformed data.
    postestimation : callable, optional
        A function of (data, model[, variable]) returning a dict with
        `data` and `model`.
    gaps : {"warn", "stop", "fill"}
        Unequally spaced time values: warn and treat as equally spaced,
        stop, or fill the missing periods with NaN.
    time_step : float, optional
        Length of a period in the units of the time dimension (nanoseconds
        for datetimes); by default the smallest difference.
    on_error : {"stop", "warn", "skip"}
        A failing series stops, warns (kept with its error) or is skipped.
    reverse : bool
        Estimate every series in reverse time order (forecasts are
        backcasts).
    progress : bool
        Report the number of estimated groups (R's progress bar).
    keep_models : bool
        Keep the fitted models (False keeps their summary only).
    save : str, optional
        Pickle the result to this file.
    **kwargs
        Further arguments of `estimate`.

    Returns
    -------
    PanelAutoResult

    Examples
    --------
    Examples 6 and 7 of Stata's xtarimau and Example 6 of xtetsu, on the
    Grunfeld data (``tests/data/grunfeld.csv`` of the repository):

    >>> import pandas as pd
    >>> import panelauto as pa
    >>> d = pd.read_csv("tests/data/grunfeld.csv")
    >>> d3 = d[d["company"] <= 3]

    xtarimau invest if company <= 3, r forecast(2) heterogeneity:

    >>> r = pa.panelauto(d3, "invest", ["company", "year"])
    >>> pa.as_data_frame(r)["aicc"].round(3).tolist()
    [240.115, 234.516, 185.175]
    >>> f = pa.panelauto_forecast(r, 2)
    >>> f.loc[0, ["mean", "lower", "upper"]].astype(float).round(2).tolist()
    [1548.23, 1309.62, 1786.84]
    >>> het = pa.panelauto_heterogeneity(r)

    xtarimau invest if company <= 3, r reverse forecast(1) (backcasts of
    1934):

    >>> b = pa.panelauto(d3, "invest", ["company", "year"], reverse=True)
    >>> f = pa.panelauto_forecast(b, 1)
    >>> f.loc[0, ["mean", "lower", "upper"]].astype(float).round(2).tolist()
    [256.07, 17.46, 494.68]

    xtarimau mvalue, r ic(bic): further arguments go to the estimator:

    >>> m = pa.panelauto(d, "mvalue", ["company", "year"], ic="bic")

    xtetsu invest if company <= 3, forecast(2):

    >>> e = pa.panelauto(d3, "invest", ["company", "year"], estimate=pa.ets)
    >>> pa.as_data_frame(e)["aicc"].round(3).tolist()
    [254.632, 254.17, 202.2]
    """
    if not isinstance(data, pd.DataFrame) or len(data) == 0:
        raise PanelAutoError("'data' must be a non-empty data frame.")
    vars       = [vars] if isinstance(vars, str) else list(vars)
    dimensions = [dimensions] if isinstance(dimensions, str) else             \
                 list(dimensions)
    if not vars or len(set(vars)) != len(vars):
        raise PanelAutoError("'vars' must be unique variable names.")
    if not dimensions or len(set(dimensions)) != len(dimensions):
        raise PanelAutoError("'dimensions' must be unique variable names.")
    missing = [v for v in vars + dimensions if v not in data.columns]
    if missing:
        raise PanelAutoError("Variables not found in 'data': "
                             + ", ".join(missing) + ".")
    if set(vars) & set(dimensions):
        raise PanelAutoError("Variables in 'vars' cannot also be dimension "
                             "variables.")
    for v in vars:
        if not pd.api.types.is_numeric_dtype(data[v]):
            raise PanelAutoError(f"Variables in 'vars' must be numeric: {v}.")
    if data[dimensions].isna().any().any():
        raise PanelAutoError("Missing values are not permitted in dimension "
                             "variables.")
    if data.duplicated(subset=dimensions).any():
        raise PanelAutoError("Each combination of dimension variables must "
                             "identify a unique observation.")
    if gaps not in ("warn", "stop", "fill"):
        raise PanelAutoError("'gaps' must be 'warn', 'stop' or 'fill'.")
    if on_error not in ("stop", "warn", "skip"):
        raise PanelAutoError("'on_error' must be 'stop', 'warn' or 'skip'.")
    if frequency is None or frequency <= 0:
        raise PanelAutoError("'frequency' must be positive.")
    estimate = auto_arima if estimate is None else estimate
    if not callable(estimate):
        raise PanelAutoError("'estimate' must be an estimation function.")
    pass_m   = _accepts(estimate, "m") and "m" not in kwargs
    post_var = postestimation is not None and                                 \
               _accepts(postestimation, "variable")
    time_dimension   = dimensions[-1]
    group_dimensions = dimensions[:-1]
    result_data = data.copy()
    models      = {}
    if group_dimensions:
        by = group_dimensions[0] if len(group_dimensions) == 1 else \
             group_dimensions
        grouped = list(data.groupby(by, sort=True,
                                    dropna=False).groups.items())
    else:
        grouped = [((), data.index)]
    for gi, (key, index) in enumerate(grouped):
        rows = data.loc[index].sort_values(time_dimension).index
        key  = key if isinstance(key, tuple) else (key,)
        group_values = dict(zip(group_dimensions, key))
        group_label  = [f"{k}={v}" for k, v in group_values.items()]
        positions, step, irregular, off =                                     \
            _time_positions(data.loc[rows, time_dimension], time_step,
                            frequency)
        last_time = data.loc[rows, time_dimension].iloc[-1]
        unfillable = off or len(set(positions)) != len(positions)
        if gaps == "fill" and unfillable:
            raise PanelAutoError(
                f"Values of '{time_dimension}'"
                + (" in group " + ", ".join(group_label) if group_label
                   else "") + " fall in the same period or between periods,"
                " so gaps = 'fill' cannot place them on a grid.")
        if irregular and gaps != "fill":
            text = (f"Unequally spaced values of '{time_dimension}'"
                    + (" in group " + ", ".join(group_label) if group_label
                       else ""))
            if gaps == "stop":
                raise PanelAutoError(text + ". Use gaps = 'warn' or 'fill'.")
            warnings.warn(text + "; the series is treated as equally "
                          "spaced.")
        if reverse:
            rows      = rows[::-1]
            positions = positions.max() + 1 - positions[::-1]
        group_data = data.loc[rows].copy()
        original   = group_data[dimensions].copy()
        if preestimation is not None:
            group_data = preestimation(group_data)
            if not isinstance(group_data, pd.DataFrame) or                    \
               len(group_data) != len(rows):
                raise PanelAutoError("'preestimation' must return a data "
                                     "frame with the same observations.")
            if not group_data[dimensions].equals(original):
                raise PanelAutoError("'preestimation' must not modify the "
                                     "dimension variables.")
        for variable in vars:
            values = group_data[variable].to_numpy(dtype=float)
            if irregular and gaps == "fill":
                filled = np.full(positions.max(), np.nan)
                filled[positions - 1] = values
                values = filled
            label = ";".join([f"variable={variable}"] + group_label)
            # distinct groups may print alike (e.g. 1 and "1"): keep both
            base, k = label, 1
            while label in models:
                k    += 1
                label = f"{base}#{k}"
            args  = dict(kwargs)
            if pass_m:
                args["m"] = frequency
            try:
                model = estimate(values, **args)
            except Exception as e:
                if on_error == "stop":
                    raise
                if on_error == "skip":
                    continue
                warnings.warn(f"Estimation failed for {label}: {e}")
                models[label] = dict(variable=variable, group=group_values,
                                     model=None, error=str(e))
                continue
            if postestimation is not None:
                out = postestimation(group_data, model, variable=variable)    \
                      if post_var else postestimation(group_data, model)
                if not isinstance(out, dict) or "data" not in out or          \
                   "model" not in out:
                    raise PanelAutoError("'postestimation' must return a "
                                         "dict containing 'data' and "
                                         "'model'.")
                if len(out["data"]) != len(rows) or                           \
                   not out["data"][dimensions].equals(original):
                    raise PanelAutoError("'postestimation' must preserve the "
                                         "observations and the dimension "
                                         "variables.")
                group_data = out["data"]
                model      = out["model"]
            models[label] = dict(variable=variable, group=group_values,
                                 model=model, error=None,
                                 last_time=last_time, step=step)
        for col in group_data.columns:
            if col not in result_data.columns:
                result_data[col] = np.nan
            result_data.loc[rows, col] = group_data[col].to_numpy()
        if progress:
            print(f"\rpanelauto: {gi + 1}/{len(grouped)} group(s)", end="",
                  flush=True)
    if progress:
        print()
    result = PanelAutoResult(
        data=result_data, models=models,
        info=dict(dimensions=dimensions, group_dimensions=group_dimensions,
                  time_dimension=time_dimension, frequency=frequency,
                  reverse=reverse, groups=len(grouped), summary=None))
    if not keep_models:
        result["info"]["summary"] = as_data_frame(result)
        for rec in result["models"].values():
            rec["model"] = None
    if save is not None:
        with open(save, "wb") as f:
            pickle.dump(result, f)
    return result


# --------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------
def model_summary(model) -> dict:
    """One row of `as_data_frame()` for a fitted model."""
    row = dict(cls=None if model is None else type(model).__name__,
               p=np.nan, d=np.nan, q=np.nan, P=np.nan, D=np.nan, Q=np.nan,
               period=np.nan, constant=None, loglik=np.nan, aic=np.nan,
               aicc=np.nan, bic=np.nan, nobs=np.nan, ncoef=np.nan,
               error_type=None, trend=None, damped=None, season=None,
               m=np.nan, alpha=np.nan, beta=np.nan, gamma=np.nan,
               phi=np.nan, sigma2=np.nan)
    if isinstance(model, ArimaFit) and model.get("arma") is not None:
        a = model["arma"]
        names = model["coef_names"]
        row.update(p=a[0], d=a[5], q=a[1], P=a[2], D=a[6], Q=a[3],
                   period=a[4],
                   constant=any(n in ("intercept", "mean", "drift")
                                for n in names),
                   loglik=model["loglik"], aic=model["aic"],
                   aicc=model.get("aicc", np.nan),
                   bic=model.get("bic", np.nan), nobs=model["nobs"],
                   ncoef=len(model["coef"]))
    elif isinstance(model, EtsFit):
        e, t, s, dmp = model["components"]
        row.update(loglik=model["loglik"], aic=model["aic"],
                   aicc=model["aicc"], bic=model["bic"], nobs=model["nobs"],
                   ncoef=len(model["par"]), error_type=e, trend=t,
                   damped=dmp, season=s, m=model["m"], alpha=model["alpha"],
                   beta=np.nan if model["beta"] is None else model["beta"],
                   gamma=np.nan if model["gamma"] is None else model["gamma"],
                   phi=np.nan if model["phi"] is None else model["phi"],
                   sigma2=model["sigma2"])
    row["class"] = row.pop("cls")
    return row


def _group_columns(group: dict, reserved) -> dict:
    out = {}
    for k, v in group.items():
        name = k
        while name in reserved:
            name = "group_" + name
        out[name] = v
    return out


def as_data_frame(x: PanelAutoResult) -> pd.DataFrame:
    """
    One row per series: the variable, the grouping dimensions, the class of
    the model, the ARIMA orders p, d, q, P, D, Q and the period, the
    constant, the log-likelihood, AIC, AICc, BIC, the numbers of
    observations and coefficients, for ETS fits their components and
    parameters, and the error message of a failed estimation (Stata's
    r(models) of xtarimau and xtetsu).
    """
    if x["info"].get("summary") is not None:
        return x["info"]["summary"]
    rows = []
    for name, rec in x["models"].items():
        row  = model_summary(rec["model"])
        base = {"variable": rec["variable"]}
        cols = list(row) + ["error"]
        base.update(_group_columns(rec["group"], set(cols) | {"variable"}))
        base.update(row)
        base["error"] = rec["error"]
        rows.append(pd.Series(base, name=name))
    if not rows:
        return pd.DataFrame(columns=["variable"] + list(model_summary(None))
                            + ["error"])
    out = pd.DataFrame(rows)
    order = ["variable"] + [c for c in out.columns if c not in
                            ["variable", "class"] + list(model_summary(None))
                            + ["error"]] + ["class", "p", "d", "q", "P", "D",
                                            "Q", "period", "constant",
                                            "loglik", "aic", "aicc", "bic",
                                            "nobs", "ncoef"]
    order += ETS_COLUMNS + ["error"]
    out = out[order]
    if out["error_type"].isna().all():
        out = out.drop(columns=ETS_COLUMNS)
    return out


def panelauto_heterogeneity(x: PanelAutoResult) -> pd.DataFrame:
    """
    For every variable and every ARIMA order or ETS component (error_type
    1 A, 2 M; trend and season 0 N, 1 A, 2 M; damped 0 or 1, as Stata's
    xtetsu): the number of series, of distinct values, the mode and its
    share, the mean and the standard deviation.
    """
    table = as_data_frame(x).copy()
    if "error_type" in table:
        table["error_type"] = table["error_type"].map({"A": 1, "M": 2})
        table["trend"]  = table["trend"].map({"N": 0, "A": 1, "M": 2})
        table["season"] = table["season"].map({"N": 0, "A": 1, "M": 2})
        table["damped"] = table["damped"].map(
            lambda v: np.nan if v is None else float(v))
    orders = [o for o in ("p", "d", "q", "P", "D", "Q", "error_type",
                          "trend", "damped", "season") if o in table]
    out = []
    for variable in pd.unique(table["variable"]):
        sub = table[table["variable"] == variable]
        for order in orders:
            values = pd.to_numeric(sub[order], errors="coerce").dropna()
            if values.empty:
                continue
            counts = values.value_counts(sort=False).sort_index()
            mode   = counts.idxmax()
            out.append(dict(variable=variable, order=order,
                            series=len(values), distinct=len(counts),
                            mode=float(mode),
                            modal_share=counts.max() / len(values),
                            mean=values.mean(),
                            sd=values.std(ddof=1) if len(values) > 1
                            else np.nan))
    return pd.DataFrame(out, columns=["variable", "order", "series",
                                      "distinct", "mode", "modal_share",
                                      "mean", "sd"])


def summary(x: PanelAutoResult) -> dict:
    """`models` (as_data_frame()) and `heterogeneity`."""
    return dict(models=as_data_frame(x),
                heterogeneity=panelauto_heterogeneity(x))


def panelauto_forecast(x: PanelAutoResult, h: int = 1,
                       level: float = 95) -> pd.DataFrame:
    """
    Forecasts of all models h periods ahead, with prediction intervals at
    `level` (R's panelauto_forecast(), Stata's r(forecasts)). With
    `reverse = True`, the forecasts are backcasts and `time` is NaN.
    """
    if not isinstance(h, (int, np.integer)) or h < 1:
        raise PanelAutoError("'h' must be a positive whole number.")
    if not 0 < level < 100:
        raise PanelAutoError("'level' must be a number between 0 and 100.")
    info = x["info"]
    if info.get("summary") is not None:
        raise PanelAutoError("The models were dropped (keep_models = False).")
    rows = []
    for name, rec in x["models"].items():
        model = rec["model"]
        if model is None:
            continue
        if isinstance(model, ArimaFit):
            fc = forecast_arima(model, h, level)
        elif isinstance(model, EtsFit):
            fc = forecast_ets(model, h, level)
        elif hasattr(model, "forecast"):
            fc = model.forecast(h, level)
        else:
            raise PanelAutoError(f"Forecasting failed for {name}: the model "
                                 "has no forecast method.")
        mean  = np.asarray(fc["mean"], dtype=float)
        lower = np.asarray(fc["lower"], dtype=float).reshape(h, -1)[:, 0]
        upper = np.asarray(fc["upper"], dtype=float).reshape(h, -1)[:, 0]
        if info["reverse"]:
            time = [np.nan] * h
        else:
            last, step = rec["last_time"], rec["step"]
            if isinstance(step, str):            # calendar months
                months = int(step[:-1])
                time = [last + pd.DateOffset(months=months * k)
                        for k in range(1, h + 1)]
            elif isinstance(last, pd.Timestamp):
                time = [last + pd.Timedelta(int(step * k), "ns")
                        for k in range(1, h + 1)]
            else:
                time = [float(last) + step * k for k in range(1, h + 1)]
        for k in range(h):
            row = {"variable": rec["variable"]}
            row.update(_group_columns(rec["group"],
                                      {"variable", "step", "time", "mean",
                                       "lower", "upper"}))
            row.update(step=k + 1, time=time[k], mean=mean[k],
                       lower=lower[k], upper=upper[k])
            rows.append(row)
    cols = ["variable"] + [c for c in (rows[0] if rows else {}) if c not in
                           ("variable", "step", "time", "mean", "lower",
                            "upper")] + ["step", "time", "mean", "lower",
                                         "upper"]
    return pd.DataFrame(rows, columns=cols)
