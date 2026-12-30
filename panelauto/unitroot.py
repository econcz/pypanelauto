import math
import warnings
import numpy as np
from numba import njit

# The tests of differencing used by auto.arima() of the R package forecast
# (9.1.0): ndiffs(test = "kpss") with urca::ur.kpss(type = "mu",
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
# STL (stl.f of R, with robustness weights)
# --------------------------------------------------------------------------
@njit(cache=True)
def _stlest(y, n, length, ideg, xs, nleft, nright, w, userw, rw):
    # loess estimate at xs from y[nleft..nright] (1-based indices); with
    # userw, the neighborhood weights are multiplied by the robustness
    # weights rw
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
            if userw:
                w[j - 1] *= rw[j - 1]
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
def _stless(y, n, length, ideg, njump, userw, rw):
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
            v, ok = _stlest(y, n, length, ideg, i, nleft, nright, res,
                            userw, rw)
            ys[i - 1] = v if ok else y[i - 1]
    elif newnj == 1:
        nsh    = (length + 1) // 2
        nleft  = 1
        nright = length
        for i in range(1, n + 1):
            if i > nsh and nright != n:
                nleft  += 1
                nright += 1
            v, ok = _stlest(y, n, length, ideg, i, nleft, nright, res,
                            userw, rw)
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
            v, ok = _stlest(y, n, length, ideg, i, nleft, nright, res,
                            userw, rw)
            ys[i - 1] = v if ok else y[i - 1]
    if newnj != 1:
        for i in range(1, n - newnj + 1, newnj):
            delta = (ys[i + newnj - 1] - ys[i - 1]) / newnj
            for j in range(i + 1, i + newnj):
                ys[j - 1] = ys[i - 1] + delta * (j - i)
        k = ((n - 1) // newnj) * newnj + 1
        if k != n:
            v, ok = _stlest(y, n, length, ideg, n, nleft, nright, res,
                            userw, rw)
            ys[n - 1] = v if ok else y[n - 1]
            if k != n - 1:
                delta = (ys[n - 1] - ys[k - 1]) / (n - k)
                for j in range(k + 1, n):
                    ys[j - 1] = ys[k - 1] + delta * (j - k)
    return ys


@njit(cache=True)
def _stlss(y, n, np_, ns, isdeg, nsjump, userw, rw):
    season = np.zeros(n + 2 * np_)
    for j in range(1, np_ + 1):
        k     = (n - j) // np_ + 1
        work1 = np.empty(k)
        work3 = np.ones(k)
        for i in range(1, k + 1):
            work1[i - 1] = y[(i - 1) * np_ + j - 1]
            if userw:
                work3[i - 1] = rw[(i - 1) * np_ + j - 1]
        work2 = np.zeros(k + 2)
        work2[1:k + 1] = _stless(work1, k, ns, isdeg, nsjump, userw, work3)
        work4  = np.zeros(k)
        nright = min(ns, k)
        v, ok  = _stlest(work1, k, ns, isdeg, 0, 1, nright, work4,
                         userw, work3)
        work2[0] = v if ok else work2[1]
        nleft  = max(1, k - ns + 1)
        v, ok  = _stlest(work1, k, ns, isdeg, k + 1, nleft, k, work4,
                         userw, work3)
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


def _psort(a0, ind):
    # R's psort() of stl.f (partial sorting, Singleton's algorithm), kept
    # exactly, as R's robustness weights depend on it
    n  = len(a0)
    ni = len(ind)
    a  = [0.0] + list(a0)
    ind = [0] + list(ind)
    if n < 2 or ni == 0:
        return a[1:]
    il = [0] * 17; iu = [0] * 17; indl = [0] * 17; indu = [0] * 17
    jl, ju = 1, ni
    indl[1], indu[1] = 1, ni
    i, j, m = 1, n, 1
    k = l = 0
    t = 0.0
    lab = 161
    while True:
        if lab == 161:
            lab = 10 if i < j else 166
        elif lab == 166:
            m -= 1
            if m == 0:
                return a[1:]
            i, j, jl, ju = il[m], iu[m], indl[m], indu[m]
            lab = 173 if jl <= ju else 166
        elif lab == 173:
            lab = 10 if j - i > 10 else 174
        elif lab == 10:
            k = i
            ij = (i + j) // 2
            t = a[ij]
            if a[i] > t:
                a[ij] = a[i]; a[i] = t; t = a[ij]
            l = j
            if a[j] < t:
                a[ij] = a[j]; a[j] = t; t = a[ij]
                if a[i] > t:
                    a[ij] = a[i]; a[i] = t; t = a[ij]
            while True:
                l -= 1
                if a[l] <= t:
                    tt = a[l]
                    while True:
                        k += 1
                        if a[k] >= t:
                            break
                    if k > l:
                        break
                    a[l] = a[k]; a[k] = tt
            indl[m] = jl; indu[m] = ju
            p = m
            m += 1
            lab = 173
            if l - i <= j - k:
                il[p] = k; iu[p] = j; j = l
                while True:
                    if jl > ju:
                        lab = 166; break
                    if ind[ju] > j:
                        ju -= 1
                    else:
                        break
                if lab != 166:
                    indl[p] = ju + 1
            else:
                il[p] = i; iu[p] = l; i = k
                while True:
                    if jl > ju:
                        lab = 166; break
                    if ind[jl] < i:
                        jl += 1
                    else:
                        break
                if lab != 166:
                    indu[p] = jl - 1
        elif lab == 174:
            if i != 1:
                i -= 1
                while True:
                    i += 1
                    if i == j:
                        break
                    t = a[i + 1]
                    if a[i] > t:
                        k = i
                        while True:
                            a[k + 1] = a[k]
                            k -= 1
                            if t >= a[k]:
                                break
                        a[k + 1] = t
                lab = 166
            else:
                lab = 161


def _stl(y, m: int, robust: bool = False):
    """
    R's stl(ts(y, frequency = m), s.window = 11[, robust = TRUE]): the
    seasonal and trend components and the robustness weights (inner = 2 and
    outer = 0, or inner = 1 and outer = 15 with `robust`).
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
    ni, no = (1, 15) if robust else (2, 0)
    trend  = np.zeros(n)
    season = np.zeros(n)
    rw     = np.ones(n)
    userw  = False
    k      = 0
    while True:
        for _ in range(ni):
            w1 = y - trend
            w2 = _stlss(w1, n, m, ns, 0, math.ceil(ns / 10), userw, rw)
            w3 = _stlma(_stlma(_stlma(w2, n + 2 * m, m), n + m + 1, m),
                        n + 2, 3)
            w1 = _stless(w3, n, nl, 1, math.ceil(nl / 10), False, rw)
            season = w2[m:m + n] - w1
            trend  = _stless(y - season, n, nt, 1, math.ceil(nt / 10),
                             userw, rw)
        k += 1
        if k > no:
            break
        # stlrwt(): bisquare weights of the residuals scaled by 6 MAD, with
        # the "median" of R's partial sort psort(), which leaves short
        # segments at the start unsorted
        r    = np.abs(y - trend - season)
        mid1 = n // 2 + 1
        mid2 = n - mid1 + 1
        rs   = _psort(r, [mid1, mid2])
        cmad = 3.0 * (rs[mid1 - 1] + rs[mid2 - 1])
        c9   = 0.999 * cmad
        c1   = 0.001 * cmad
        with np.errstate(divide="ignore", invalid="ignore"):  # cmad = 0
            rw = np.where(r <= c1, 1.0,
                          np.where(r <= c9, (1.0 - (r / cmad) ** 2) ** 2,
                                   0.0))
        userw = True
    if no <= 0:
        rw = np.ones(n)
    return season, trend, rw


def _rmean(x) -> float:
    """
    R's mean() without the missing values: the sum in two passes, so that the
    mean of equal values is exact.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return math.nan
    s = math.fsum(x) / x.size if np.isfinite(x).all() else float(np.mean(x))
    return s + math.fsum(x - s) / x.size if math.isfinite(s) else s


def _lm_predict(X, y, ok):
    """
    The predictions of R's lm(y ~ X) for all rows, estimated on the rows
    `ok`: a column that depends on the columns before it (tolerance 1e-7) is
    left out, as in R's QR decomposition, e.g. if a season is never observed.
    """
    Z    = X[ok]
    Q    = np.zeros((Z.shape[0], 0))
    keep = []
    for j in range(Z.shape[1]):
        v  = Z[:, j].copy()
        nv = np.sqrt(v @ v)
        for _ in range(2):
            v -= Q @ (Q.T @ v)
        nr = np.sqrt(v @ v)
        if nr > 0 and nr >= 1e-7 * nv:
            Q = np.column_stack((Q, v / nr))
            keep.append(j)
    beta = np.linalg.lstsq(Z[:, keep], y[ok], rcond=None)[0]
    return X[:, keep] @ beta


def na_interp(x, m: int = 1) -> np.ndarray:
    """
    forecast's na.interp(): linear interpolation of missing values for
    non-seasonal or short series; otherwise a regression on Fourier terms
    and a polynomial trend, a robust STL decomposition, and linear
    interpolation of the seasonally adjusted series plus the seasonal
    component.
    """
    x     = np.asarray(x, dtype=float).copy()
    missg = np.isnan(x)
    if not missg.any():
        return x
    if int((~missg).sum()) < 2:
        raise ValueError("need at least two non-missing values to "
                         "interpolate")
    orig  = x.copy()
    n     = x.size
    tt    = np.arange(1, n + 1, dtype=float)
    idx   = tt[~missg]
    lo, hi = np.nanmin(x), np.nanmax(x)
    rng   = hi - lo
    linear = m <= 1 or int((~missg).sum()) <= 2 * m
    if linear:
        return np.interp(tt, idx, x[~missg])
    # lm(x ~ fourier(x, K) + poly(tt, degree))
    K    = min(m // 2, 5)
    cols = [np.ones(n)]
    for k in range(1, K + 1):
        p = k / m
        if (2 * p) % 1 != 0:
            cols.append(np.sin(2 * np.pi * p * tt))
        cols.append(np.cos(2 * np.pi * p * tt))
    deg = min(max(n // 10, 1), 6)
    z   = (tt - tt.mean()) / tt.std()
    # poly(): orthogonal polynomials
    poly = np.linalg.qr(np.vander(z, deg + 1, increasing=True))[0][:, 1:]
    X    = np.column_stack(cols + [poly])
    x[missg] = _lm_predict(X, x, ~missg)[missg]
    season, _, _ = _stl(x, m, robust=True)
    sa    = x - season
    sa    = np.interp(tt, idx, sa[~missg])
    x[missg] = sa[missg] + season[missg]
    if x.max() > hi + 0.5 * rng or x.min() < lo - 0.5 * rng:
        return np.interp(tt, idx, orig[~missg])
    return x


def seasonal_strength(y, m: int) -> float:
    """
    forecast's seas.heuristic(): the seasonal strength max(0, min(1,
    1 - var(R) / var(R + S))) of mstl(), i.e. stl(s.window = 11) for one
    seasonal period `m`; missing values are interpolated by na.interp()
    and left out of the variances, as in R.
    """
    y     = np.asarray(y, dtype=float)
    if m < 2 or y.size <= 2 * m:
        # stl() of R
        raise ValueError("series is not periodic or has less than two "
                         "periods")
    missg = np.isnan(y)
    x     = na_interp(y, m) if missg.any() else y
    season, trend, _ = _stl(x, m)
    rem = (x - season - trend)[~missg]
    s   = season[~missg]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = 1 - np.var(rem, ddof=1) / np.var(rem + s, ddof=1)
    # as R's min() and max(), NaN is kept (e.g. a series of zeros)
    return math.nan if math.isnan(v) else max(0.0, min(1.0, float(v)))


def _seas_test(x, m: int, D: int) -> bool:
    # runTests() of nsdiffs(): an error of the test gives no difference
    try:
        return bool(seasonal_strength(x, m) > 0.64)
    except (ValueError, np.linalg.LinAlgError) as e:
        warnings.warn(f"The seasonal unit root test encountered an error "
                      f"when testing for seasonal difference {D + 1}: {e}; "
                      f"{D} seasonal differences will be used.",
                      RuntimeWarning, stacklevel=3)
        return False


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
    dodiff = _seas_test(x, m, D)
    while dodiff and D < max_D:
        D += 1
        x  = x[m:] - x[:-m]
        if is_constant(x):
            return D
        if x.size >= 2 * m and D < max_D:
            dodiff = _seas_test(x, m, D)
        else:
            dodiff = False
    return D
