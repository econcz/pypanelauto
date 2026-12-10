import math
import numpy as np
from numba import njit

# The tests of differencing used by auto.arima() of the R package forecast
# (9.0): ndiffs(test = "kpss") with urca::ur.kpss(type = "mu",
# use.lag = trunc(3 * sqrt(n) / 13)) and nsdiffs(test = "seas"), the seasonal
# strength of an STL decomposition (mstl() = stl(s.window = 11), Cleveland
# et al., 1990) above 0.64.


def is_constant(x) -> bool:
    """
    forecast's is.constant(): all.equal(x, rep(x[1], length(x))), i.e. a mean
    relative difference of at most 1.5e-8.
    """
    x = np.asarray(x, dtype=float).ravel()
    # a missing value differs from a number in all.equal(): a series with
    # missing values is constant only if all values are missing
    miss = np.isnan(x)
    if miss.any():
        return bool(miss.all())
    if x.size <= 1:
        return True
    out = x == x[0]
    if out.all():
        return True
    t  = x[~out]
    xy = np.sum(np.abs(t - x[0])) / t.size
    xn = np.sum(np.abs(t)) / t.size
    if math.isfinite(xn) and xn > 1.5e-8:
        xy = xy / xn
    return bool(xy <= 1.5e-8)


def kpss_stat(x) -> float:
    """
    The KPSS statistic of urca::ur.kpss(x, type = "mu", use.lag =
    trunc(3 * sqrt(n) / 13)) (Kwiatkowski et al., 1992).
    """
    x  = np.asarray(x, dtype=float)
    n  = x.size
    l  = int(3 * math.sqrt(n) / 13)
    e  = x - x.mean()
    S  = np.cumsum(e)
    s2 = np.sum(e ** 2) / n
    out = 0.0
    for i in range(1, l + 1):
        out += (1 - i / (l + 1)) * np.dot(e[i:], e[:n - i])
    return float((np.sum(S ** 2) / n ** 2) / (s2 + 2 / n * out))


def kpss_pvalue(stat: float) -> float:
    """
    approx(cval, c(0.10, 0.05, 0.025, 0.01), xout = stat, rule = 2) with the
    critical values 0.347, 0.463, 0.574 and 0.739 of the level test.
    """
    cv = (0.347, 0.463, 0.574, 0.739)
    pv = (0.10, 0.05, 0.025, 0.01)
    if stat <= cv[0]:
        return pv[0]
    if stat >= cv[3]:
        return pv[3]
    for i in range(3):
        if stat <= cv[i + 1]:
            return pv[i] + (pv[i + 1] - pv[i]) * (stat - cv[i]) /             \
                   (cv[i + 1] - cv[i])
    return pv[3]


def ndiffs(x, alpha: float = 0.05, max_d: int = 2) -> int:
    """
    forecast's ndiffs(test = "kpss"): the number of first differences that
    make the series level-stationary by the KPSS test at `alpha`.
    """
    alpha = min(max(alpha, 0.01), 0.1)
    x = np.asarray(x, dtype=float).ravel()
    x = x[~np.isnan(x)]
    d = 0
    if is_constant(x):
        return d
    dodiff = kpss_pvalue(kpss_stat(x)) < alpha
    while dodiff and d < max_d:
        d += 1
        x  = np.diff(x)
        if is_constant(x):
            return d
        dodiff = kpss_pvalue(kpss_stat(x)) < alpha
    return d


# --------------------------------------------------------------------------
# STL (stl.f of R, without robustness weights)
# --------------------------------------------------------------------------
@njit(cache=True)
def _stlest(y, n, length, ideg, xs, nleft, nright, w):
    # loess estimate at xs from y[nleft..nright] (1-based indices)
    rng = n - 1.0
    h   = max(xs - nleft, nright - xs)
    if length > n:
        h += (length - n) // 2
    h9 = 0.999 * h
    h1 = 0.001 * h
    a  = 0.0
    for j in range(nleft, nright + 1):
        w[j - 1] = 0.0
        r = abs(j - xs)
        if r <= h9:
            if r <= h1:
                w[j - 1] = 1.0
            else:
                w[j - 1] = (1.0 - (r / h) ** 3) ** 3
            a += w[j - 1]
    if a <= 0.0:
        return np.nan, False
    for j in range(nleft, nright + 1):
        w[j - 1] /= a
    if h > 0.0 and ideg > 0:
        a = 0.0
        for j in range(nleft, nright + 1):
            a += w[j - 1] * j
        b = xs - a
        c = 0.0
        for j in range(nleft, nright + 1):
            c += w[j - 1] * (j - a) ** 2
        if math.sqrt(c) > 0.001 * rng:
            b /= c
            for j in range(nleft, nright + 1):
                w[j - 1] *= b * (j - a) + 1.0
    ys = 0.0
    for j in range(nleft, nright + 1):
        ys += w[j - 1] * y[j - 1]
    return ys, True


@njit(cache=True)
def _stless(y, n, length, ideg, njump):
    ys  = np.zeros(n)
    res = np.zeros(n)
    if n < 2:
        ys[0] = y[0]
        return ys
    newnj  = min(njump, n - 1)
    nleft  = 0
    nright = 0
    if length >= n:
        nleft  = 1
        nright = n
        for i in range(1, n + 1, newnj):
            v, ok = _stlest(y, n, length, ideg, i, nleft, nright, res)
            ys[i - 1] = v if ok else y[i - 1]
    elif newnj == 1:
        nsh    = (length + 1) // 2
        nleft  = 1
        nright = length
        for i in range(1, n + 1):
            if i > nsh and nright != n:
                nleft  += 1
                nright += 1
            v, ok = _stlest(y, n, length, ideg, i, nleft, nright, res)
            ys[i - 1] = v if ok else y[i - 1]
    else:
        nsh = (length + 1) // 2
        for i in range(1, n + 1, newnj):
            if i < nsh:
                nleft  = 1
                nright = length
            elif i >= n - nsh + 1:
                nleft  = n - length + 1
                nright = n
            else:
                nleft  = i - nsh + 1
                nright = length + i - nsh
            v, ok = _stlest(y, n, length, ideg, i, nleft, nright, res)
            ys[i - 1] = v if ok else y[i - 1]
    if newnj != 1:
        for i in range(1, n - newnj + 1, newnj):
            delta = (ys[i + newnj - 1] - ys[i - 1]) / newnj
            for j in range(i + 1, i + newnj):
                ys[j - 1] = ys[i - 1] + delta * (j - i)
        k = ((n - 1) // newnj) * newnj + 1
        if k != n:
            v, ok = _stlest(y, n, length, ideg, n, nleft, nright, res)
            ys[n - 1] = v if ok else y[n - 1]
            if k != n - 1:
                delta = (ys[n - 1] - ys[k - 1]) / (n - k)
                for j in range(k + 1, n):
                    ys[j - 1] = ys[k - 1] + delta * (j - k)
    return ys


@njit(cache=True)
def _stlss(y, n, np_, ns, isdeg, nsjump):
    season = np.zeros(n + 2 * np_)
    for j in range(1, np_ + 1):
        k     = (n - j) // np_ + 1
        work1 = np.empty(k)
        for i in range(1, k + 1):
            work1[i - 1] = y[(i - 1) * np_ + j - 1]
        work2 = np.zeros(k + 2)
        work2[1:k + 1] = _stless(work1, k, ns, isdeg, nsjump)
        work4  = np.zeros(k)
        nright = min(ns, k)
        v, ok  = _stlest(work1, k, ns, isdeg, 0, 1, nright, work4)
        work2[0] = v if ok else work2[1]
        nleft  = max(1, k - ns + 1)
        v, ok  = _stlest(work1, k, ns, isdeg, k + 1, nleft, k, work4)
        work2[k + 1] = v if ok else work2[k]
        for mm in range(1, k + 3):
            season[(mm - 1) * np_ + j - 1] = work2[mm - 1]
    return season


def _stlma(x: np.ndarray, n: int, length: int) -> np.ndarray:
    newn = n - length + 1
    ave  = np.zeros(newn)
    v    = float(np.sum(x[:length]))
    ave[0] = v / length
    for j in range(2, newn + 1):
        v -= x[j - 2]
        v += x[length + j - 2]
        ave[j - 1] = v / length
    return ave


def _nextodd(x: float) -> int:
    y = round(x)                                 # rounds half to even, as R
    return int(y if y % 2 else y + 1)


def seasonal_strength(y, m: int) -> float:
    """
    forecast's seas.heuristic(): the seasonal strength max(0, min(1,
    1 - var(R) / var(R + S))) of mstl(), i.e. stl(s.window = 11) for one
    seasonal period `m`.
    """
    y  = np.asarray(y, dtype=float)
    n  = y.size
    ns = 11
    nt = _nextodd(math.ceil(1.5 * m / (1 - 1.5 / ns)))
    nl = _nextodd(m)
    nt = max(3, nt)
    nt += 0 if nt % 2 else 1
    nl = max(3, nl)
    nl += 0 if nl % 2 else 1
    trend  = np.zeros(n)
    season = np.zeros(n)
    for _ in range(2):
        w1 = y - trend
        w2 = _stlss(w1, n, m, ns, 0, math.ceil(ns / 10))
        w3 = _stlma(_stlma(_stlma(w2, n + 2 * m, m), n + m + 1, m), n + 2, 3)
        w1 = _stless(w3, n, nl, 1, math.ceil(nl / 10))
        season = w2[m:m + n] - w1
        trend  = _stless(y - season, n, nt, 1, math.ceil(nt / 10))
    rem = y - season - trend
    return max(0.0, min(1.0, 1 - np.var(rem, ddof=1) /
                        np.var(rem + season, ddof=1)))


def nsdiffs(x, m: int, max_D: int = 1) -> int:
    """
    forecast's nsdiffs(test = "seas"): one seasonal difference if the
    seasonal strength exceeds 0.64.
    """
    x = np.asarray(x, dtype=float).ravel()
    D = 0
    if is_constant(x):
        return D
    if m <= 1:
        raise ValueError("Non seasonal data")
    if m >= x.size:
        return 0
    dodiff = seasonal_strength(x, m) > 0.64
    while dodiff and D < max_D:
        D += 1
        x  = x[m:] - x[:-m]
        if is_constant(x):
            return D
        if x.size >= 2 * m and D < max_D:
            dodiff = seasonal_strength(x, m) > 0.64
        else:
            dodiff = False
    return D
