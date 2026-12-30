import math
import numpy       as np
import scipy.stats as stats
from numba     import njit
from .optim    import lbfgsb, nmmin
from .unitroot import is_constant, na_interp
from .errors   import PanelAutoError

# ets() of the R package forecast (9.1.0, R/ets.R, R/etsforecast.R and
# src/etscalc.c): the exponential smoothing state space models of Hyndman
# et al. (2002, 2008), their initial states, Nelder-Mead estimation of the
# likelihood, admissibility conditions, model selection and forecasts.
# Error: 1 A, 2 M; trend and season: 0 N, 1 A, 2 M.

LETTERS_E = ("A", "M")
LETTERS_T = ("N", "A", "M")


@njit(cache=True, error_model="numpy")
def _fcast(l, b, s, m, trend, season, phi, h):
    f       = np.empty(h)
    phistar = phi
    phipow  = phi
    for i in range(h):
        if trend == 0:
            f[i] = l
        elif trend == 1:
            f[i] = l + phistar * b
        elif b < 0:
            f[i] = np.nan
        else:
            f[i] = l * b ** phistar
        j = m - 1 - i
        while j < 0:
            j += m
        if season == 1:
            f[i] = f[i] + s[j]
        elif season == 2:
            f[i] = f[i] * s[j]
        if i < h - 1:
            if abs(phi - 1) < 1e-10:
                phistar = phistar + 1
            else:
                phipow  = phipow * phi
                phistar = phistar + phipow
    return f


@njit(cache=True, error_model="numpy")
def _etscalc(y, m, x0, err, trend, season, alpha, beta, gamma, phi, nmse):
    # etscalc(): the likelihood n log(sum e^2) (+ 2 sum log|f|), the errors,
    # fitted values, states and the multistep mean squared errors
    n = len(y)
    p = len(x0)
    if season == 0:
        m = 1
    l = x0[0]
    b = x0[1] if trend > 0 else 0.0
    s = x0[1 + (1 if trend > 0 else 0):].copy() if season > 0                 \
        else np.zeros(0)
    states = np.full((n + 1, p), np.nan)
    states[0, :] = x0
    e     = np.full(n, np.nan)
    fits  = np.full(n, np.nan)
    amse  = np.zeros(nmse)
    denom = np.zeros(nmse)
    lik   = 0.0
    lik2  = 0.0
    for i in range(n):
        oldl = l
        oldb = b
        olds = s.copy()
        f    = _fcast(oldl, oldb, olds, m, trend, season, phi, nmse)
        if math.isnan(f[0]):
            return np.nan, e, fits, states, amse
        fits[i] = f[0]
        e[i]    = y[i] - f[0] if err == 1 else (y[i] - f[0]) / f[0]
        for j in range(nmse):
            if i + j < n:
                denom[j] += 1
                tmp       = 0.0 if math.isnan(y[i + j]) else y[i + j] - f[j]
                amse[j]   = (amse[j] * (denom[j] - 1) + tmp * tmp) / denom[j]
        if trend == 0:
            q    = oldl
            phib = 0.0
        elif trend == 1:
            phib = phi * oldb
            q    = oldl + phib
        elif abs(phi - 1) < 1e-10:
            phib = oldb
            q    = oldl * oldb
        else:
            phib = oldb ** phi
            q    = oldl * phib
        miss = math.isnan(y[i])
        if miss:
            pp = q
        elif season == 0:
            pp = y[i]
        elif season == 1:
            pp = y[i] - olds[m - 1]
        else:
            pp = 1e10 if abs(olds[m - 1]) < 1e-10 else y[i] / olds[m - 1]
        l = q + alpha * (pp - q)
        if trend > 0:
            if trend == 1:
                r = l - oldl
            else:
                r = 1e10 if abs(oldl) < 1e-10 else l / oldl
            b = phib + (beta / alpha) * (r - phib)
        if season > 0:
            if miss:
                t = olds[m - 1]
            elif season == 1:
                t = y[i] - q
            else:
                t = 1e10 if abs(q) < 1e-10 else y[i] / q
            s[0] = olds[m - 1] + gamma * (t - olds[m - 1])
            for j in range(1, m):
                s[j] = olds[j - 1]
        states[i + 1, 0] = l
        k = 1
        if trend > 0:
            states[i + 1, 1] = b
            k = 2
        for j in range(len(s)):
            states[i + 1, k + j] = s[j]
        if not miss:
            lik += e[i] * e[i]
        lik2 += math.log(abs(f[0]))
    lik = n * math.log(lik)
    if err == 2:
        lik += 2 * lik2
    return lik, e, fits, states, amse


def _decompose(y: np.ndarray, m: int, mult: bool) -> np.ndarray:
    # decompose(): classical decomposition by centered moving averages
    n = len(y)
    w = np.full(m, 1.0 / m) if m % 2 else                                     \
        np.concatenate(([0.5], np.ones(m - 1), [0.5])) / m
    k = len(w)
    o = k // 2
    trend = np.full(n, np.nan)
    for i in range(n):
        if i + o - (k - 1) < 0 or i + o > n - 1:
            continue
        trend[i] = sum(w[j] * y[i + o - j] for j in range(k))
    season = y / trend if mult else y - trend
    figure = np.array([np.nanmean(season[i::m]) if
                       np.any(~np.isnan(season[i::m])) else np.nan
                       for i in range(m)])
    figure = figure / figure.mean() if mult else figure - figure.mean()
    return figure[np.arange(n) % m]


def _initstate(y: np.ndarray, trend: int, season: int, m: int) -> np.ndarray:
    # initstate(): the initial level, growth and seasonal states
    n = len(y)
    if season:
        y = na_interp(y, m)
        if n < 4:
            raise PanelAutoError("not enough data for a seasonal model")
        if n < 3 * m:
            t = np.arange(1, n + 1, dtype=float)
            X = np.column_stack((np.ones(n), t, np.sin(2 * np.pi * t / m),
                                 np.cos(2 * np.pi * t / m)))
            c = np.linalg.solve(X.T @ X, X.T @ y)
            seasonal = y - (c[0] + c[1] * t) if season == 1 else              \
                       y / (c[0] + c[1] * t)
        else:
            seasonal = _decompose(y, m, season == 2)
        seas = seasonal[1:m][::-1].copy()
        if season == 1:
            ysa = y - seasonal
        else:
            seas = np.maximum(seas, 0.01)
            if seas.sum() > m:
                seas = seas / np.sum(seas + 0.01)
            ysa = y / np.maximum(seasonal, 0.01)
    else:
        m    = 1
        seas = np.zeros(0)
        ysa  = y
    maxn = min(max(10, 2 * m), len(ysa))
    # a window with enough observations after leading missing values
    have = np.nonzero(~np.isnan(ysa))[0]
    need = 1 if trend == 0 else 2
    if have.size < need:
        raise PanelAutoError("not enough non-missing observations", code=2001)
    have = have[have < max(maxn, have[need - 1] + 1)]
    y0   = ysa[have]
    if trend == 0:
        return np.concatenate(([y0.mean()], seas))
    X = np.column_stack((np.ones(have.size), have + 1.0))
    c = np.linalg.solve(X.T @ X, X.T @ y0)
    a, sl = c[0], c[1]
    if trend == 1:
        l0, b0 = a, sl
        if abs(l0 + b0) < 1e-8:
            l0 *= 1 + 0.001
            b0 *= 1 - 0.001
    else:
        l0 = a + sl
        if abs(l0) < 1e-8:
            l0 = 1e-7
        b0 = (a + 2 * sl) / l0
        l0 = l0 / b0
        if abs(b0) > 1e10:
            b0 = math.copysign(1e10, b0)
        if l0 < 1e-8 or b0 < 1e-8:
            l0 = max(y0[0], 0.001)
            b0 = max(y0[1] / y0[0], 0.001)
    return np.concatenate(([l0, b0], seas))


def _initparam(trend, season, damped, lower, upper, m, bounds):
    lo, up = np.array(lower, float), np.array(upper, float)
    if bounds == "admissible":
        lo[:3] = 0.0
        up[:3] = 0.001
    alpha = lo[0] + 0.2 * (up[0] - lo[0]) / m
    if alpha > 1 or alpha < 0:
        alpha = lo[0] + 0.002
    par = [alpha]
    if trend:
        up[1] = min(up[1], alpha)
        beta  = lo[1] + 0.1 * (up[1] - lo[1])
        if beta < 0 or beta > alpha:
            beta = alpha - 0.001
        par.append(beta)
    if season:
        up[2] = min(up[2], 1 - alpha)
        gamma = lo[2] + 0.05 * (up[2] - lo[2])
        if gamma < 0 or gamma > 1 - alpha:
            gamma = 1 - alpha - 0.001
        par.append(gamma)
    if damped:
        phi = lo[3] + 0.99 * (up[3] - lo[3])
        if phi < 0 or phi > 1:
            phi = up[3] - 0.001
        par.append(phi)
    return np.array(par)


def _admissible(alpha, beta, gamma, phi, m) -> bool:
    if phi < 0 or phi > 1 + 1e-8:
        return False
    if gamma is None:
        if alpha < 1 - 1 / phi or alpha > 1 + 1 / phi:
            return False
        if beta is not None:
            if beta < alpha * (phi - 1) or beta > (1 + phi) * (2 - alpha):
                return False
    elif m > 1:
        bb = 0.0 if beta is None else beta
        if gamma < max(1 - 1 / phi - alpha, 0) or gamma > 1 + 1 / phi - alpha:
            return False
        if alpha < 1 - 1 / phi - gamma * (1 - m + phi + phi * m) /            \
                   (2 * phi * m):
            return False
        if bb < -(1 - phi) * (gamma / m + alpha):
            return False
        P = np.concatenate(([phi * (1 - alpha - gamma),
                             alpha + bb - alpha * phi + gamma - 1],
                            np.full(m - 2, alpha + bb - alpha * phi),
                            [alpha + bb - phi, 1.0]))
        try:
            roots = np.roots(P[::-1])
        except np.linalg.LinAlgError:
            return False
        if roots.size and not np.max(np.abs(roots)) <= 1 + 1e-10:
            return False
    return True


def _checkparam(alpha, beta, gamma, phi, lower, upper, bounds, m) -> bool:
    if bounds != "admissible":
        if alpha is not None and (alpha < lower[0] or alpha > upper[0]):
            return False
        if beta is not None and (beta < lower[1] or beta > alpha or
                                 beta > upper[1]):
            return False
        if phi is not None and (phi < lower[3] or phi > upper[3]):
            return False
        if gamma is not None and (gamma < lower[2] or gamma > 1 - alpha or
                                  gamma > upper[2]):
            return False
    if bounds != "usual":
        if not _admissible(alpha, beta, gamma, 1.0 if phi is None else phi, m):
            return False
    return True


class EtsFit(dict):
    """
    A fitted ETS model, the equivalent of R's "ets" object: `method` (e.g.
    "ETS(M,Ad,M)"), `components` (error, trend, season, damped), `par`,
    `alpha`, `beta`, `gamma`, `phi`, `initstate`, `states`, `loglik`, `aic`,
    `aicc`, `bic`, `sigma2`, `mse`, `amse`, `fitted`, `residuals`, `m`,
    `nobs`, `k` (parameters and initial states plus one) and `models`
    (all estimated models).
    """
    __getattr__ = dict.get

    def __repr__(self) -> str:
        return f"<EtsFit {self.get('method')}>"


def _target(par, y, nstate, err, trend, season, damped, lower, upper, bounds,
            m, nmse):
    k     = 0
    alpha = par[k]
    beta = gamma = phi = None
    if trend:
        k += 1
        beta = par[k]
    if season:
        k += 1
        gamma = par[k]
    if damped:
        k += 1
        phi = par[k]
    mm = m if season else 1
    if not _checkparam(alpha, beta, gamma, phi, lower, upper, bounds, mm):
        return math.inf
    np_  = len(par)
    init = np.array(par[np_ - nstate:], dtype=float)
    if season:
        init = np.append(init, mm * (season == 2)
                         - init[1 + (trend > 0):nstate].sum())
        if season == 2 and init[1 + (trend > 0):].min() < 0:
            return math.inf
    lik = _etscalc(y, mm, init, err, trend, season, alpha,
                   beta if trend else 0.0, gamma if season else 0.0,
                   phi if damped else 1.0, nmse)[0]
    if math.isnan(lik):
        return math.inf
    return max(lik, -1e10)


def _model(y, err, trend, season, damped, lower, upper, bounds, freq, nmse):
    m      = freq if season else 1
    ny     = len(y)
    par    = _initparam(trend, season, damped, lower, upper, m, bounds)
    try:
        init = _initstate(y, trend, season, m)
    except (PanelAutoError, ValueError, np.linalg.LinAlgError):
        return None
    nstate = len(init)
    par    = np.concatenate((par, init))
    np_    = len(par)
    if np_ >= ny - 1:
        return None
    fn = lambda p: _target(p, y, nstate, err, trend, season, damped, lower,
                           upper, bounds, m, nmse)
    try:
        par, _, _, _ = nmmin(par, fn, maxit=2000)
    except FloatingPointError:
        return None
    k = 0
    alpha = par[k]
    beta = gamma = phi = None
    if trend:
        k += 1
        beta = par[k]
    if season:
        k += 1
        gamma = par[k]
    if damped:
        k += 1
        phi = par[k]
    init = par[np_ - nstate:].copy()
    if season:
        init = np.append(init, m * (season == 2)
                         - init[1 + (trend > 0):nstate].sum())
    lik, e, fits, states, amse = _etscalc(
        y, m, init, err, trend, season, alpha, beta if trend else 0.0,
        gamma if season else 0.0, phi if damped else 1.0, nmse)
    if math.isnan(lik):
        return None
    npar   = np_ + 1
    aic    = lik + 2 * npar
    method = f"ETS({LETTERS_E[err - 1]},{LETTERS_T[trend]}"                   \
             f"{'d' if damped else ''},{LETTERS_T[season]})"
    return EtsFit(method=method, components=(LETTERS_E[err - 1],
                  LETTERS_T[trend], LETTERS_T[season], bool(damped)),
                  error=err, trend=trend, season=season, damped=bool(damped),
                  m=freq, par=par, alpha=alpha, beta=beta, gamma=gamma, phi=phi,
                  initstate=init, states=states, lik=lik, loglik=-0.5 * lik,
                  aic=aic, bic=lik + math.log(ny) * npar,
                  aicc=aic + (2 * npar * (npar + 1) / (ny - npar - 1)
                              if ny != npar + 1 else math.inf),
                  mse=amse[0], amse=float(np.mean(amse)),
                  sigma2=float(np.nansum(e ** 2)) / (ny - np_), residuals=e,
                  fitted=fits, nobs=ny, k=npar)


def _zzhw(x, alpha, beta, gamma, seasonal, m, expo, l0, b0, s0):
    # zzhw(): the Holt-Winters recursions with the starting values l0, b0, s0
    n      = len(x)
    level  = np.empty(n + 1)
    trend  = np.empty(n + 1)
    season = np.empty(n + max(m, 1))
    fits   = np.empty(n)
    level[0], trend[0] = l0, b0
    season[:m] = s0
    with np.errstate(all="ignore"):
        for i in range(n):
            l, b, s = level[i], trend[i], season[i]
            if math.isnan(s):
                s = 0.0 if seasonal == 1 else 1.0
            q  = l * b if expo else l + b
            if seasonal == 1:
                fits[i] = q + s
                la = sa = x[i] - fits[i]
            else:
                fits[i] = q * s
                la = x[i] / np.float64(s) - q
                sa = x[i] / np.float64(q) - s
            if math.isnan(x[i]):
                la = sa = 0.0
            level[i + 1]  = q + alpha * la
            trend[i + 1]  = beta * (np.float64(level[i + 1]) / l if expo else
                                    level[i + 1] - l)                         \
                            + (1 - beta) * b
            season[i + m] = s + gamma * sa if gamma else s
    res = x - fits
    return float(np.nansum(res ** 2)), fits, res, level, trend, season


def _holtwinters(x, m, freq, trend, season, alpha=None):
    """
    HoltWintersZZ(): simple exponential smoothing (trend 0) or the methods of
    Holt (1 additive, 2 multiplicative trend) and Holt-Winters (season 1 or
    2), with simple starting values and the smoothing parameters that
    minimize the sum of squared errors. ets() of R uses it for constant and
    for very short series.
    """
    n = len(x)
    if season == 2 and (np.isnan(x).any() or x.min() <= 0):
        raise PanelAutoError("data must be positive")
    full = na_interp(x, freq)
    b0   = 0.0
    if not season:
        m, l0, s0 = 1, full[0], np.ones(1)
        if trend:
            if n < 2:
                raise PanelAutoError("not enough observations", code=2001)
            b0 = full[1] / full[0] if trend == 2 else full[1] - full[0]
    else:
        if n < 2 * m:
            raise PanelAutoError("not enough observations", code=2001)
        l0 = full[:m].mean()
        b0 = (full[m:2 * m].mean() - l0) / m
        s0 = full[:m] - l0 if season == 1 else full[:m] / l0
    free = [alpha is None, trend > 0, season > 0]
    base = [0.0 if alpha is None else alpha, 0.0, 0.0]

    def run(p):
        q, k = list(base), 0
        for i in range(3):
            if free[i]:
                q[i] = float(p[k])
                k   += 1
        return q, _zzhw(x, *q, season, m, trend == 2, l0, b0, s0)

    par = np.zeros(0)
    if any(free):
        a     = 0.2 / m if alpha is None else alpha
        start = [a, 0.1 * a, 0.05 * (1 - a)]
        start = [v for v, use in zip(start, free) if use]
        try:
            par, _, conv = lbfgsb(start, lambda p: run(p)[1][0],
                                  np.zeros(len(start)), np.ones(len(start)))
        except (FloatingPointError, ZeroDivisionError, ValueError):
            raise PanelAutoError("optimization failure") from None
        if 0 < conv <= 50:
            raise PanelAutoError("optimization failure")
    (al, be, ga), (sse, fits, res, level, tr, se) = run(par)
    states = [level] + ([tr] if trend else [])
    if season:
        states += [se[m - 1 - i:m - 1 - i + n + 1] for i in range(m)]
    states = np.column_stack(states)
    err    = 2 if season == 2 or trend == 2 else 1
    par    = [al] + [be] * (trend > 0) + [ga] * (season > 0)
    with np.errstate(all="ignore"):
        sig2 = float(np.nanmean((res / fits if err == 2 else res) ** 2))
    method = f"ETS({LETTERS_E[err - 1]},{LETTERS_T[trend]},{LETTERS_T[season]})"
    nan    = math.nan
    return EtsFit(method=method, components=(LETTERS_E[err - 1],
                  LETTERS_T[trend], LETTERS_T[season], False),
                  error=err, trend=trend, season=season, damped=False, m=m,
                  par=np.concatenate((par, states[0])), alpha=al,
                  beta=be if trend else None, gamma=ga if season else None,
                  phi=None, initstate=states[0].copy(), states=states, lik=nan,
                  loglik=nan, aic=nan, bic=nan, aicc=nan, mse=nan, amse=nan,
                  sse=sse, sigma2=sig2, residuals=res, fitted=fits, nobs=n,
                  k=len(par) + states.shape[1] + 1, holtwinters=True)


def _short(y, m, freq, ts, ss):
    # ets(): the methods of Holt-Winters, Holt or simple exponential smoothing
    # for a series too short for the likelihood
    trend = 2 if ts == "M" else 1
    if ss in "AM":
        try:
            return _holtwinters(y, m, freq, trend, 1 if ss == "A" else 2)
        except (PanelAutoError, ValueError):
            pass
    if ts in "AM":
        try:
            return _holtwinters(y, m, freq, trend, 0)
        except (PanelAutoError, ValueError):
            pass
    fit1 = fit2 = None
    if not (ts == "N" and ss == "N"):
        try:
            fit1 = _holtwinters(y, m, freq, trend, 0)
        except (PanelAutoError, ValueError):
            pass
    try:
        fit2 = _holtwinters(y, m, freq, 0, 0)
    except (PanelAutoError, ValueError):
        pass
    if fit2 is None:
        raise PanelAutoError("not enough observations", code=2001)
    return fit1 if fit1 is not None and fit1["sigma2"] < fit2["sigma2"]       \
        else fit2


def ets(y, m: int = 1, model: str | None = None, damped: bool | None = None,
        additive_only: bool = False, allow_multiplicative_trend: bool = False,
        restrict: bool = True, ic: str = "aicc", bounds: str = "both",
        lower=(1e-4, 1e-4, 1e-4, 0.8), upper=(0.9999, 0.9999, 0.9999, 0.98),
        nmse: int = 3) -> EtsFit:
    """
    Find the best exponential smoothing state space model ETS(E,T,S) of a
    time series by an information criterion, as ets() of the R package
    forecast.

    Parameters
    ----------
    y : array_like
        The time series; missing values (NaN) are filtered over, as in R.
        A very short series is estimated by the methods of Holt-Winters,
        Holt or simple exponential smoothing, without a likelihood
        (`holtwinters` is True, and the criteria are NaN).
    m : int
        The seasonal period (R's frequency()).
    model : str, optional
        Three letters: error (A, M, Z), trend (N, A, M, Z), season (N, A, M,
        Z); Z chooses. By default "ZZZ", but a constant series gets simple
        exponential smoothing with alpha = 0.99999, as in R.
    damped : bool, optional
        Damped trends only (True), none (False) or both (None).
    additive_only, allow_multiplicative_trend, restrict : bool
        Restrictions of the model space.
    ic : {"aicc", "aic", "bic"}
        Selection criterion.
    bounds : {"both", "usual", "admissible"}
        Parameter space.
    lower, upper : sequence of 4 floats
        Bounds of alpha, beta, gamma and phi.
    nmse : int
        Horizon of the average multistep mean squared error (1 to 30).

    Returns
    -------
    EtsFit
    """
    y = np.asarray(y, dtype=float).ravel()
    if y.size == 0 or np.isnan(y).all():
        raise PanelAutoError("no observations", code=2000)
    if model is None and is_constant(y):
        fit = _holtwinters(y, 1, max(1, int(m)), 0, 0, alpha=0.99999)
        fit.update(method="Simple exponential smoothing", models=[], ic=ic,
                   x=y)
        return fit
    model = "ZZZ" if model is None else model.upper()
    if len(model) != 3 or model[0] not in "AMZ" or model[1] not in "NAMZ"    \
       or model[2] not in "NAMZ":
        raise PanelAutoError("model must be three letters: error A, M or Z; "
                             "trend N, A, M or Z; season N, A, M or Z")
    if ic not in ("aicc", "aic", "bic"):
        raise PanelAutoError("ic must be 'aicc', 'aic' or 'bic'")
    if bounds not in ("both", "usual", "admissible"):
        raise PanelAutoError("bounds must be 'both', 'usual' or 'admissible'")
    if not 1 <= nmse <= 30:
        raise PanelAutoError("nmse must be between 1 and 30")
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if np.any(upper < lower):
        raise PanelAutoError("lower limits must be less than upper limits")
    n  = len(y)
    m  = max(1, int(m))
    es, ts, ss = model
    if n <= m:
        ss = "N"
    if m == 1:
        if ss in "AM":
            raise PanelAutoError("Nonseasonal data")
        ss = "N"
    if m > 24:
        if ss in "AM":
            raise PanelAutoError("Frequency too high")
        ss = "N"
    if restrict:
        if (es == "A" and (ts == "M" or ss == "M")) or                        \
           (es == "M" and ts == "M" and ss == "A") or                         \
           (additive_only and (es == "M" or ts == "M" or ss == "M")):
            raise PanelAutoError("Forbidden model combination")
    pos = np.nanmin(y) > 0
    if not pos and es == "M":
        raise PanelAutoError("Inappropriate model for data with negative or "
                             "zero values")
    if damped is True and ts == "N":
        raise PanelAutoError("Forbidden model combination")
    npars = 2 + 2 * (ts in "AM") + m * (ss in "AM") +                         \
            (int(damped) if damped is not None else 0)
    if np.count_nonzero(~np.isnan(y)) <= npars + 4:
        fit = _short(y, m, max(1, int(m)), ts, ss)
        fit.update(models=[], ic=ic, x=y)
        return fit
    E = (1, 2) if es == "Z" else ((1,) if es == "A" else (2,))
    T = ((0, 1, 2) if allow_multiplicative_trend else (0, 1)) if ts == "Z"   \
        else ((0,) if ts == "N" else ((1,) if ts == "A" else (2,)))
    S = (0, 1, 2) if ss == "Z" else                                           \
        ((0,) if ss == "N" else ((1,) if ss == "A" else (2,)))
    D = (True, False) if damped is None else (bool(damped),)
    best, best_ic, models = None, math.inf, []
    for e_ in E:
        for t_ in T:
            for s_ in S:
                for d_ in D:
                    if t_ == 0 and d_:
                        continue
                    if restrict:
                        if e_ == 1 and (t_ == 2 or s_ == 2):
                            continue
                        if e_ == 2 and t_ == 2 and s_ == 1:
                            continue
                        if additive_only and (e_ == 2 or t_ == 2 or s_ == 2):
                            continue
                    if not pos and e_ == 2:
                        continue
                    fit = _model(y, e_, t_, s_, d_, lower, upper, bounds, m,
                                 nmse)
                    if fit is None:
                        continue
                    models.append(dict(method=fit["method"], error=e_,
                                       trend=t_, damped=int(d_), season=s_,
                                       alpha=fit["alpha"], beta=fit["beta"],
                                       gamma=fit["gamma"], phi=fit["phi"],
                                       loglik=fit["loglik"], aic=fit["aic"],
                                       aicc=fit["aicc"], bic=fit["bic"],
                                       sigma2=fit["sigma2"], k=fit["k"]))
                    val = fit[ic]
                    # -Inf (a perfect fit) is accepted, as in R
                    if not math.isnan(val) and val < best_ic:
                        best, best_ic = fit, val
    if best is None:
        raise PanelAutoError("No model able to be fitted")
    best["models"] = models
    best["ic"]     = ic
    best["x"]      = y
    return best


# --------------------------------------------------------------------------
# forecasts: class1(), class2(), class3() of forecast's pegelsresid.C /
# etsforecast.R
# --------------------------------------------------------------------------
def _class1(h, last, trend, season, damped, m, sigma2, alpha, beta, gamma,
            phi):
    p  = len(last)
    Hm = np.zeros(p)
    Hm[0] = 1.0
    if season == 1:
        Hm[p - 1] = 1.0
    if trend == 1:
        Hm[1] = phi if damped else 1.0
    F = np.zeros((p, p))
    F[0, 0] = 1.0
    if trend == 1:
        F[0, 1] = F[1, 1] = phi if damped else 1.0
    if season == 1:
        F[p - m, p - 1] = 1.0
        if m > 1:
            F[p - m + 1:p, p - m:p - 1] = np.eye(m - 1)
    G = np.zeros(p)
    G[0] = alpha
    if trend == 1:
        G[1] = beta
    if season == 1:
        G[p - m] = gamma      # the first seasonal state
    mu = np.empty(h)
    cj = np.zeros(max(h - 1, 1))
    Fj = np.eye(p)
    for i in range(h - 1):
        mu[i] = Hm @ Fj @ last
        cj[i] = Hm @ Fj @ G
        Fj    = Fj @ F
    mu[h - 1] = Hm @ Fj @ last
    vr = np.concatenate(([sigma2], sigma2 * (1 + np.cumsum(cj[:h - 1] ** 2))))\
         if h > 1 else np.array([sigma2])
    return mu, vr, np.concatenate((cj, [0.0]))[:h]


def _class2(h, last, trend, season, damped, m, sigma2, alpha, beta, gamma,
            phi):
    mu, _, cj = _class1(h, last, trend, season, damped, m, sigma2, alpha,
                        beta, gamma, phi)
    theta = np.zeros(h)
    theta[0] = mu[0] * mu[0]
    for j in range(1, h):
        theta[j] = mu[j] * mu[j] + sigma2 * sum(
            cj[k] ** 2 * theta[j - k - 1] for k in range(j))
    return mu, (1 + sigma2) * theta - mu * mu


def _class3(h, last, trend, damped, m, sigma2, alpha, beta, gamma, phi):
    p  = len(last)
    H2 = np.concatenate((np.zeros(m - 1), [1.0])).reshape(1, -1)
    if trend == 0:
        H1 = np.array([[1.0]])
        F1 = np.array([[1.0]])
        G1 = np.array([[alpha]])
    else:
        ph = phi if damped else 1.0
        H1 = np.array([[1.0, ph]])
        F1 = np.array([[1.0, ph], [0.0, ph]])
        G1 = np.array([[alpha], [beta]]) @ H1
    F2 = np.zeros((m, m))
    F2[0, m - 1] = 1.0
    F2[1:, :m - 1] = np.eye(m - 1)
    G2 = np.zeros((m, m))
    G2[0, m - 1] = gamma
    Mh  = np.outer(last[:p - m], last[p - m:])
    Vh  = np.zeros((Mh.size, Mh.size))
    H21 = np.kron(H2, H1)
    F21 = np.kron(F2, F1)
    G21 = np.kron(G2, G1)
    K   = np.kron(G2, F1) + np.kron(F2, G1)
    mu  = np.empty(h)
    vr  = np.empty(h)
    for i in range(h):
        mu[i] = (H1 @ Mh @ H2.T).item()
        vr[i] = (1 + sigma2) * (H21 @ Vh @ H21.T).item() + sigma2 * mu[i] ** 2
        vM = Mh.flatten(order="F").reshape(-1, 1)
        Vh = F21 @ Vh @ F21.T + sigma2 * (F21 @ Vh @ G21.T + G21 @ Vh @ F21.T
             + K @ (Vh + vM @ vM.T) @ K.T + sigma2 * G21 @ (3 * Vh + 2 * vM
             @ vM.T) @ G21.T)
        Mh = F1 @ Mh @ F2.T + G1 @ Mh @ G2.T * sigma2
    return mu, vr


def forecast_ets(fit: dict, h: int = 10, level=(80, 95)) -> dict:
    """
    forecast.ets(): point forecasts and analytical prediction intervals of
    the model classes 1-3 (Hyndman et al., 2008); a multiplicative trend
    and an additive error with a multiplicative season have point forecasts
    only.

    Returns
    -------
    dict with `mean`, `var`, `lower` and `upper` (h x len(level)) and
    `level`.
    """
    last  = fit["states"][-1]
    trend, season, err = fit["trend"], fit["season"], fit["error"]
    damped, m = fit["damped"], fit["m"] if season else 1
    phi   = fit["phi"] if damped else 1.0
    beta  = fit["beta"] if fit["beta"] is not None else 0.0
    gamma = fit["gamma"] if fit["gamma"] is not None else 0.0
    if trend == 2 or (err == 1 and season == 2):
        s = last[1 + (trend > 0):] if season else np.zeros(0)
        mean = _fcast(last[0], last[1] if trend else 0.0, s, m, trend, season, phi, h)
        var  = np.full(h, np.nan)
    elif err == 1:
        mean, var, _ = _class1(h, last, trend, season, damped, m,
                               fit["sigma2"], fit["alpha"], beta, gamma, phi)
    elif season != 2:
        mean, var = _class2(h, last, trend, season, damped, m, fit["sigma2"],
                            fit["alpha"], beta, gamma, phi)
    else:
        mean, var = _class3(h, last, trend, damped, m, fit["sigma2"],
                            fit["alpha"], beta, gamma, phi)
    level = np.atleast_1d(np.asarray(level, dtype=float))
    z     = stats.norm.ppf(0.5 + level / 200)
    # a variance of 0 can be slightly negative by rounding (NaN is kept)
    var   = np.maximum(var, 0.0)
    sd    = np.sqrt(var)
    return dict(mean=mean, var=var, level=level,
                lower=mean[:, None] - np.outer(sd, z),
                upper=mean[:, None] + np.outer(sd, z))
