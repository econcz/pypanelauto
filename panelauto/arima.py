import math
import warnings
import numpy        as np
import scipy.linalg as sla
from numba   import njit
from .optim  import optim, optimhess
from .errors import PanelAutoError


def _rlog(x: float) -> float:
    """log() as in R: -Inf at 0, NaN for negative values."""
    if x > 0:
        return math.log(x)
    return -math.inf if x == 0 else math.nan


def _rdiv(a: float, b: float) -> float:
    """a / b as in R: +-Inf for a nonzero a and b = 0, NaN for 0 / 0."""
    if b != 0:
        return a / b
    if a == 0 or math.isnan(a):
        return math.nan
    return math.copysign(math.inf, a)

# stats::arima() of R (src/library/stats/R/arima.R and src/arima.c): the
# exact Gaussian likelihood by the Kalman filter of Gardner, Harvey and
# Phillips (1980), the conditional sum of squares, the parameter transforms
# and the CSS-ML fit, ported so that the estimates are those of R.


# --------------------------------------------------------------------------
# helpers of arima.c
# --------------------------------------------------------------------------
def _partrans(p: int, raw: np.ndarray) -> np.ndarray:
    # tanh to (-1, 1), then the Durbin-Levinson recursions to the AR
    # coefficients
    new  = np.tanh(raw[:p]).astype(float)
    work = new.copy()
    for j in range(1, p):
        a = new[j]
        for k in range(j):
            work[k] -= a * new[j - k - 1]
        new[:j] = work[:j]
    return new


def _invpartrans(p: int, phi: np.ndarray) -> np.ndarray:
    new  = np.array(phi[:p], dtype=float)
    work = new.copy()
    for j in range(p - 1, 0, -1):
        a = new[j]
        for k in range(j):
            work[k] = (new[k] + a * new[j - k - 1]) / (1 - a * a)
        new[:j] = work[:j]
    return np.arctanh(new)


def undo_pars(par: np.ndarray, arma: list) -> np.ndarray:
    """ARIMA_undoPars(): the AR parameters from their transformed values."""
    mp, mq, msp = arma[0], arma[1], arma[2]
    res = np.array(par, dtype=float)
    if mp > 0:
        res[:mp] = _partrans(mp, par)
    v = mp + mq
    if msp > 0:
        res[v:v + msp] = _partrans(msp, par[v:])
    return res


def inv_trans(par: np.ndarray, arma: list) -> np.ndarray:
    """ARIMA_Invtrans(): the transformed values of the AR parameters."""
    mp, mq, msp = arma[0], arma[1], arma[2]
    res = np.array(par, dtype=float)
    if mp > 0:
        res[:mp] = _invpartrans(mp, par)
    v = mp + mq
    if msp > 0:
        res[v:v + msp] = _invpartrans(msp, par[v:])
    return res


def grad_trans(par: np.ndarray, arma: list) -> np.ndarray:
    """ARIMA_Gradtrans(): the Jacobian of the AR transformation."""
    eps = 1e-3
    mp, mq, msp = arma[0], arma[1], arma[2]
    n = len(par)
    A = np.eye(n)
    if mp > 0:
        w1 = np.array(par[:mp], dtype=float)
        w2 = _partrans(mp, w1)
        for i in range(mp):
            w1[i] += eps
            w3 = _partrans(mp, w1)
            A[i, :mp] = (w3 - w2) / eps
            w1[i] -= eps
    if msp > 0:
        v  = mp + mq
        w1 = np.array(par[v:v + msp], dtype=float)
        w2 = _partrans(msp, w1)
        for i in range(msp):
            w1[i] += eps
            w3 = _partrans(msp, w1)
            A[i + v, v:v + msp] = (w3 - w2) / eps
            w1[i] -= eps
    return A


def trans_pars(par: np.ndarray, arma: list, trans: bool):
    """
    ARIMA_transPars(): the full AR (phi) and MA (theta) polynomials of a
    multiplicative seasonal ARMA model.
    """
    mp, mq, msp, msq, ns = arma[0], arma[1], arma[2], arma[3], arma[4]
    p = mp + ns * msp
    q = mq + ns * msq
    params = np.array(par, dtype=float)
    if trans:
        if mp > 0:
            params[:mp] = _partrans(mp, par)
        v = mp + mq
        if msp > 0:
            params[v:v + msp] = _partrans(msp, par[v:])
    phi   = np.zeros(p)
    theta = np.zeros(q)
    if ns > 0:
        phi[:mp]   = params[:mp]
        theta[:mq] = params[mp:mp + mq]
        for j in range(msp):
            phi[(j + 1) * ns - 1] += params[j + mp + mq]
            for i in range(mp):
                phi[(j + 1) * ns + i] -= params[i] * params[j + mp + mq]
        for j in range(msq):
            theta[(j + 1) * ns - 1] += params[j + mp + mq + msp]
            for i in range(mq):
                theta[(j + 1) * ns + i] += params[i + mp] *                    \
                                           params[j + mp + mq + msp]
    else:
        phi[:mp]   = params[:mp]
        theta[:mq] = params[mp:mp + mq]
    return phi, theta


@njit(cache=True)
def _inclu2(np_, xnext, xrow, ynext, d, rbar, thetab):
    xrow[:] = xnext
    ithisr  = 0
    for i in range(np_):
        if xrow[i] != 0.0:
            xi  = xrow[i]
            di  = d[i]
            dpi = di + xi * xi
            d[i] = dpi
            cbar = di / dpi
            sbar = xi / dpi
            for k in range(i + 1, np_):
                xk      = xrow[k]
                rbthis  = rbar[ithisr]
                xrow[k] = xk - xi * rbthis
                rbar[ithisr] = cbar * rbthis + sbar * xk
                ithisr += 1
            xk        = ynext
            ynext     = xk - xi * thetab[i]
            thetab[i] = cbar * thetab[i] + sbar * xk
            if di == 0.0:
                return
        else:
            ithisr = ithisr + np_ - i - 1


def get_q0(phi: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """
    getQ0(): the initial state covariance of an ARMA process (Gardner,
    Harvey and Phillips, 1980).
    """
    return _get_q0(np.asarray(phi, dtype=float), np.asarray(theta,
                                                             dtype=float))


@njit(cache=True)
def _get_q0(phi, theta):
    p, q = len(phi), len(theta)
    r    = max(p, q + 1)
    np_  = r * (r + 1) // 2
    nrbar = np_ * (np_ - 1) // 2
    V    = np.empty(np_)
    ind  = 0
    for j in range(r):
        vj = 1.0 if j == 0 else (theta[j - 1] if j - 1 < q else 0.0)
        for i in range(j, r):
            vi = 1.0 if i == 0 else (theta[i - 1] if i - 1 < q else 0.0)
            V[ind] = vi * vj
            ind   += 1
    P = np.zeros(r * r)
    if r == 1:
        out = np.empty((1, 1))
        out[0, 0] = 1.0 if p == 0 else 1.0 / (1.0 - phi[0] ** 2)
        return out
    if p > 0:
        rbar   = np.zeros(nrbar)
        thetab = np.zeros(np_)
        xnext  = np.zeros(np_)
        xrow   = np.zeros(np_)
        ind    = 0
        ind1   = -1
        npr    = np_ - r
        npr1   = npr + 1
        indj   = npr
        ind2   = npr - 1
        for j in range(r):
            phij = phi[j] if j < p else 0.0
            xnext[indj] = 0.0
            indj += 1
            indi  = npr1 + j
            for i in range(j, r):
                ynext = V[ind]
                ind  += 1
                phii  = phi[i] if i < p else 0.0
                if j != r - 1:
                    xnext[indj] = -phii
                    if i != r - 1:
                        xnext[indi] -= phij
                        ind1 += 1
                        xnext[ind1] = -1.0
                xnext[npr] = -phii * phij
                ind2 += 1
                if ind2 >= np_:
                    ind2 = 0
                xnext[ind2] += 1.0
                _inclu2(np_, xnext, xrow, ynext, P, rbar, thetab)
                xnext[ind2] = 0.0
                if i != r - 1:
                    xnext[indi] = 0.0
                    indi += 1
                    xnext[ind1] = 0.0
        ithisr = nrbar - 1
        im     = np_ - 1
        for i in range(np_):
            bi = thetab[im]
            jm = np_ - 1
            for j in range(i):
                bi -= rbar[ithisr] * P[jm]
                ithisr -= 1
                jm     -= 1
            P[im] = bi
            im   -= 1
        # re-order P
        ind = npr
        for i in range(r):
            xnext[i] = P[ind]
            ind += 1
        ind  = np_ - 1
        ind1 = npr - 1
        for i in range(npr):
            P[ind] = P[ind1]
            ind  -= 1
            ind1 -= 1
        P[:r] = xnext[:r]
    else:
        # backsubstitution for a moving average process
        indn = np_
        ind  = np_
        for i in range(r):
            for j in range(i + 1):
                ind -= 1
                P[ind] = V[ind]
                if j != 0:
                    indn -= 1
                    P[ind] += P[indn]
    # unpack to a full matrix (column-major as in R)
    ind = np_
    for i in range(r - 1, 0, -1):
        for j in range(r - 1, i - 1, -1):
            ind -= 1
            P[r * i + j] = P[ind]
    for i in range(r - 1):
        for j in range(i + 1, r):
            P[i + r * j] = P[j + r * i]
    return P.reshape((r, r)).T.copy()           # column-major as in R


def ts_conv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """TSconv(): the product of two polynomials."""
    return np.convolve(np.asarray(a, float), np.asarray(b, float))


class StateSpace(dict):
    """The state space form of an ARIMA model (R's makeARIMA())."""
    __getattr__ = dict.get


def make_arima(phi, theta, Delta, kappa: float = 1e6) -> StateSpace:
    """makeARIMA(): the state space form with the Gardner (1980) Q0."""
    phi, theta, Delta = (np.asarray(v, dtype=float) for v in (phi, theta,
                                                               Delta))
    p, q = len(phi), len(theta)
    r    = max(p, q + 1)
    d    = len(Delta)
    rd   = r + d
    Z    = np.concatenate(([1.0], np.zeros(r - 1), Delta))
    T    = np.zeros((rd, rd))
    if p > 0:
        T[:p, 0] = phi
    if r > 1:
        for i in range(1, r):
            T[i - 1, i] = 1.0
    if d > 0:
        T[r, :] = Z
        if d > 1:
            for i in range(r + 1, r + d):
                T[i, i - 1] = 1.0
    if q < r - 1:
        theta = np.concatenate((theta, np.zeros(r - 1 - q)))
    R  = np.concatenate(([1.0], theta, np.zeros(d)))
    V  = np.outer(R, R)
    a  = np.zeros(rd)
    P  = np.zeros((rd, rd))
    Pn = np.zeros((rd, rd))
    if r > 1:
        Pn[:r, :r] = get_q0(phi, theta)
    else:
        Pn[0, 0] = 1.0 / (1 - phi[0] ** 2) if p > 0 else 1.0
    if d > 0:
        for i in range(r, r + d):
            Pn[i, i] = kappa
    return StateSpace(phi=phi, theta=theta, Delta=Delta, Z=Z, a=a, P=P, T=T,
                      V=V, h=0.0, Pn=Pn)


def arima_like(y: np.ndarray, mod: StateSpace, up: int = 0,
               give_resid: bool = False):
    """
    ARIMA_Like(): the Kalman filter; returns (ssq, sumlog, nu[, resid]) and
    updates the state a, P and Pn of `mod` as R does.
    """
    ssq, sumlog, nu, resid = _arima_like(
        np.asarray(y, dtype=float), np.asarray(mod["phi"], dtype=float),
        np.asarray(mod["theta"], dtype=float),
        np.asarray(mod["Delta"], dtype=float), mod["a"], mod["P"],
        mod["Pn"], up, give_resid)
    if give_resid:
        return ssq, sumlog, nu, resid
    return ssq, sumlog, nu


@njit(cache=True)
def _arima_like(y, phi, theta, delta, a, P, Pnew, up, give_resid):
    n  = len(y)
    rd = len(a)
    p, q, d = len(phi), len(theta), len(delta)
    r  = rd - d
    sumlog = 0.0
    ssq    = 0.0
    nu     = 0
    anew   = np.empty(rd)
    M      = np.empty(rd)
    mm     = np.empty((rd, rd))
    resid  = np.empty(n)
    for l in range(n):
        for i in range(r):
            tmp = a[i + 1] if i < r - 1 else 0.0
            if i < p:
                tmp += phi[i] * a[0]
            anew[i] = tmp
        if d > 0:
            for i in range(r + 1, rd):
                anew[i] = a[i - 1]
            tmp = a[0]
            for i in range(d):
                tmp += delta[i] * a[r + i]
            anew[r] = tmp
        if l > up:
            if d == 0:
                for i in range(r):
                    vi = 1.0 if i == 0 else (theta[i - 1] if i - 1 < q
                                             else 0.0)
                    for j in range(r):
                        tmp = vi if j == 0 else (vi * theta[j - 1]
                                                 if j - 1 < q else 0.0)
                        if i < p and j < p:
                            tmp += phi[i] * phi[j] * P[0, 0]
                        if i < r - 1 and j < r - 1:
                            tmp += P[i + 1, j + 1]
                        if i < p and j < r - 1:
                            tmp += phi[i] * P[j + 1, 0]
                        if j < p and i < r - 1:
                            tmp += phi[j] * P[i + 1, 0]
                        Pnew[i, j] = tmp
            else:
                # mm = TP
                for i in range(r):
                    for j in range(rd):
                        tmp = 0.0
                        if i < p:
                            tmp += phi[i] * P[0, j]
                        if i < r - 1:
                            tmp += P[i + 1, j]
                        mm[i, j] = tmp
                for j in range(rd):
                    tmp = P[0, j]
                    for k in range(d):
                        tmp += delta[k] * P[r + k, j]
                    mm[r, j] = tmp
                for i in range(1, d):
                    for j in range(rd):
                        mm[r + i, j] = P[r + i - 1, j]
                # Pnew = mm T'
                for i in range(r):
                    for j in range(rd):
                        tmp = 0.0
                        if i < p:
                            tmp += phi[i] * mm[j, 0]
                        if i < r - 1:
                            tmp += mm[j, i + 1]
                        Pnew[j, i] = tmp
                for j in range(rd):
                    tmp = mm[j, 0]
                    for k in range(d):
                        tmp += delta[k] * mm[j, r + k]
                    Pnew[j, r] = tmp
                for i in range(1, d):
                    for j in range(rd):
                        Pnew[j, r + i] = mm[j, r + i - 1]
                for i in range(q + 1):
                    vi = 1.0 if i == 0 else theta[i - 1]
                    for j in range(q + 1):
                        Pnew[i, j] += vi * (1.0 if j == 0 else theta[j - 1])
        if not math.isnan(y[l]):
            res = y[l] - anew[0]
            for i in range(d):
                res -= delta[i] * anew[r + i]
            for i in range(rd):
                tmp = Pnew[i, 0]
                for j in range(d):
                    tmp += Pnew[i, r + j] * delta[j]
                M[i] = tmp
            gain = M[0]
            for j in range(d):
                gain += delta[j] * M[r + j]
            if gain < 1e4:
                nu     += 1
                ssq    += res * res / gain
                sumlog += math.log(gain)
            resid[l] = res / math.sqrt(gain)
            for i in range(rd):
                a[i] = anew[i] + M[i] * res / gain
            for i in range(rd):
                for j in range(rd):
                    P[i, j] = Pnew[i, j] - M[i] * M[j] / gain
        else:
            for i in range(rd):
                a[i] = anew[i]
                for j in range(rd):
                    P[i, j] = Pnew[i, j]
            resid[l] = np.nan
    return ssq, sumlog, nu, resid


def arima_css(y: np.ndarray, arma: list, phi: np.ndarray, theta: np.ndarray,
              ncond: int, give_resid: bool = False):
    """ARIMA_CSS(): the conditional sum of squares (with differencing)."""
    s2, resid = _arima_css(np.asarray(y, dtype=float),
                           np.asarray(arma, dtype=np.int64),
                           np.asarray(phi, dtype=float),
                           np.asarray(theta, dtype=float), int(ncond))
    return (s2, resid) if give_resid else s2


@njit(cache=True)
def _arima_css(y, arma, phi, theta, ncond):
    n = len(y)
    w = y.copy()
    for _ in range(arma[5]):
        for l in range(n - 1, 0, -1):
            w[l] -= w[l - 1]
    ns = arma[4]
    for _ in range(arma[6]):
        for l in range(n - 1, ns - 1, -1):
            w[l] -= w[l - ns]
    p, q  = len(phi), len(theta)
    resid = np.zeros(n)
    ssq   = 0.0
    nu    = 0
    for l in range(ncond, n):
        tmp = w[l]
        for j in range(p):
            tmp -= phi[j] * w[l - j - 1]
        for j in range(min(l - ncond, q)):
            tmp -= theta[j] * resid[l - j - 1]
        resid[l] = tmp
        if not math.isnan(tmp):
            nu  += 1
            ssq += tmp * tmp
    if nu == 0:                       # 0/0 is NaN, as in R
        return np.nan, resid
    return ssq / nu, resid


def kalman_forecast(n_ahead: int, mod: StateSpace):
    """KalmanFore(): point forecasts and their variances (unscaled)."""
    a = mod["a"].copy()
    P = mod["P"].copy()
    T, V, Z, h = mod["T"], mod["V"], mod["Z"], mod["h"]
    fc  = np.empty(n_ahead)
    var = np.empty(n_ahead)
    for l in range(n_ahead):
        a      = T @ a
        fc[l]  = a @ Z
        P      = T @ P @ T.T + V
        var[l] = h + Z @ P @ Z
    return fc, var


# --------------------------------------------------------------------------
# stats::arima()
# --------------------------------------------------------------------------
def _polyroot(coef: np.ndarray) -> np.ndarray:
    # roots of 1 + c1 z + ... (R's polyroot(c(1, ...)), increasing powers)
    c = np.trim_zeros(np.asarray(coef, float), "b")
    if c.size <= 1:
        return np.array([], dtype=complex)
    return np.roots(c[::-1])


def _ar_check(ar: np.ndarray) -> bool:
    v  = np.concatenate(([1.0], -np.asarray(ar, float)))
    nz = np.nonzero(v)[0]
    p  = nz.max()
    if p == 0:
        return True
    return bool(np.all(np.abs(_polyroot(v[:p + 1])) > 1))


def ma_invert(ma: np.ndarray) -> np.ndarray:
    """maInvert(): reflect the roots of an MA polynomial inside the unit
    circle."""
    ma = np.asarray(ma, dtype=float)
    q  = len(ma)
    nz = np.nonzero(np.concatenate(([1.0], ma)))[0]
    q0 = nz.max()
    if q0 == 0:
        return ma
    roots = _polyroot(np.concatenate(([1.0], ma[:q0])))
    ind   = np.abs(roots) < 1
    if not ind.any():
        return ma
    if q0 == 1:
        return np.concatenate(([1.0 / ma[0]], np.zeros(q - q0)))
    roots[ind] = 1.0 / roots[ind]
    x = np.array([1.0 + 0j])
    for rt in roots:
        x = np.concatenate((x, [0])) - np.concatenate(([0], x)) / rt
    return np.concatenate((np.real(x[1:]), np.zeros(q - q0)))


def _solve_r(A: np.ndarray, B: np.ndarray | None = None) -> np.ndarray:
    # R's solve(): an error if A is exactly or computationally singular
    # (reciprocal condition number below .Machine$double.eps)
    A = np.atleast_2d(np.asarray(A, dtype=float))
    lu, piv = sla.lu_factor(A, check_finite=True)
    if np.any(np.diag(lu) == 0):
        raise np.linalg.LinAlgError("Lapack routine dgesv: system is "
                                    "exactly singular")
    anorm = np.linalg.norm(A, 1)
    rcond, _ = sla.lapack.dgecon(lu, anorm, norm="1")
    if rcond < np.finfo(float).eps:
        raise np.linalg.LinAlgError("system is computationally singular")
    rhs = np.eye(A.shape[0]) if B is None else B
    return sla.lu_solve((lu, piv), rhs)


class ArimaFit(dict):
    """
    A fitted ARIMA model, the equivalent of R's "Arima" object: `coef`,
    `sigma2`, `var_coef`, `mask`, `loglik`, `aic`, `arma` (p, q, P, Q, m, d,
    D), `residuals`, `nobs`, `model` (state space form), `coef_names`,
    `code` and `n_cond`; after `auto_arima()`, also `bic`, `aicc`, `xreg`,
    `x` and `fitted`.
    """
    __getattr__ = dict.get

    def __repr__(self) -> str:
        return f"<ArimaFit {arima_string(self)}>"


def _diff(x: np.ndarray, lag: int = 1, differences: int = 1) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    for _ in range(differences):
        if x.shape[0] <= lag:
            return x[:0]
        x = x[lag:] - x[:-lag]
    return x


def _lm(y: np.ndarray, X: np.ndarray):
    # lm(y ~ X - 1, na.action = na.omit): coefficients, standard errors and
    # rank (QR with column pivoting tolerance 1e-7 as R's lm())
    ok = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    y, X = y[ok], X[ok]
    n, k = X.shape
    if n == 0:
        return np.zeros(k), np.zeros(k), 0
    Q, R, piv = sla.qr(X, mode="economic", pivoting=True)
    tol  = 1e-7 * abs(R[0, 0]) if R.size else 0
    rank = int(np.sum(np.abs(np.diag(R)) > tol))
    coef = np.full(k, np.nan)
    if rank == 0:
        return coef, coef, 0
    b = sla.solve_triangular(R[:rank, :rank], Q[:, :rank].T @ y)
    coef[piv[:rank]] = b
    res  = y - X[:, piv[:rank]] @ b
    df   = n - rank
    s2   = res @ res / df if df > 0 else np.nan
    Rinv = sla.solve_triangular(R[:rank, :rank], np.eye(rank))
    se   = np.full(k, np.nan)
    se[piv[:rank]] = np.sqrt(s2 * np.sum(Rinv ** 2, axis=1))
    return coef, se, rank


def arima(x, order=(0, 0, 0), seasonal=(0, 0, 0), period: int = 1,
          xreg: np.ndarray | None = None, include_mean: bool = True,
          transform_pars: bool = True, fixed: np.ndarray | None = None,
          init: np.ndarray | None = None, method: str = "CSS-ML",
          n_cond: int | None = None, optim_method: str = "BFGS",
          kappa: float = 1e6, xreg_names: list | None = None) -> ArimaFit:
    """
    Fit an ARIMA(p,d,q)(P,D,Q)[period] model by exact maximum likelihood,
    conditional sum of squares or CSS-ML, as R's stats::arima().

    Parameters
    ----------
    x : array_like
        The time series (missing values as NaN).
    order, seasonal : tuple of int
        (p, d, q) and (P, D, Q).
    period : int
        The seasonal period (R's frequency()).
    xreg : ndarray, optional
        Regressors (n x k), e.g. a drift term.
    include_mean : bool
        Include a mean (an intercept) if the model is not differenced.
    transform_pars : bool
        Transform the AR parameters to ensure stationarity in the ML step.
    fixed, init : ndarray, optional
        Fixed parameter values (NaN = estimated) and starting values.
    method : {"CSS-ML", "ML", "CSS"}
        Fitting method.
    n_cond : int, optional
        Initial observations ignored by CSS.
    kappa : float
        Prior variance of the diffuse states.
    xreg_names : list of str, optional
        Names of the columns of xreg.

    Returns
    -------
    ArimaFit
    """
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    order    = tuple(int(v) for v in order)
    seasonal = tuple(int(v) for v in seasonal)
    if period is None or period <= 0:
        period = 1
    arma  = [order[0], order[2], seasonal[0], seasonal[2], int(period),
             order[1], seasonal[1]]
    narma = sum(arma[:4])
    Delta = np.array([1.0])
    for _ in range(order[1]):
        Delta = ts_conv(Delta, [1.0, -1.0])
    for _ in range(seasonal[1]):
        Delta = ts_conv(Delta, np.concatenate(([1.0], np.zeros(period - 1),
                                               [-1.0])))
    Delta  = -Delta[1:]
    nd     = order[1] + seasonal[1]
    n_used = int(np.sum(~np.isnan(x))) - len(Delta)
    if xreg is None:
        ncxreg = 0
        xreg   = np.zeros((n, 0))
        cn     = []
    else:
        xreg = np.asarray(xreg, dtype=float).reshape(n, -1)
        ncxreg = xreg.shape[1]
        cn = list(xreg_names) if xreg_names is not None else                  \
             (["xreg"] if ncxreg == 1 else
              [f"xreg{i + 1}" for i in range(ncxreg)])
    if include_mean and nd == 0:
        xreg   = np.column_stack((np.ones(n), xreg))
        cn     = ["intercept"] + cn
        ncxreg += 1
    if method == "CSS-ML":
        anyna = np.isnan(x).any() or (ncxreg > 0 and np.isnan(xreg).any())
        if anyna:
            method = "ML"
    if method in ("CSS", "CSS-ML"):
        ncond  = order[1] + seasonal[1] * period
        ncond1 = order[0] + period * seasonal[0]
        ncond += max(n_cond, ncond1) if n_cond is not None else ncond1
    else:
        ncond = 0
    if fixed is None:
        fixed = np.full(narma + ncxreg, np.nan)
    else:
        fixed = np.asarray(fixed, dtype=float)
        if len(fixed) != narma + ncxreg:
            raise PanelAutoError("wrong length for 'fixed'")
    mask     = np.isnan(fixed)
    no_optim = not mask.any()
    if no_optim:
        transform_pars = False
    if transform_pars:
        ind = list(range(arma[0])) + list(range(arma[0] + arma[1],
                                                arma[0] + arma[1] + arma[2]))
        if any(not mask[i] for i in ind):
            warnings.warn("some AR parameters were fixed: setting "
                          "transform_pars = False")
            transform_pars = False
    init0    = np.zeros(narma)
    parscale = np.ones(narma)
    S_v      = None
    orig_xreg = True
    if ncxreg:
        orig_xreg = (ncxreg == 1) or (not mask[narma:].all())
        if not orig_xreg:
            ok  = ~np.isnan(xreg).any(axis=1)
            _, _, Vt = sla.svd(xreg[ok], full_matrices=False,
                               lapack_driver="gesdd")
            S_v = Vt.T
            # R's svd() signs: make them reproducible as LAPACK's dgesdd
            xreg = xreg @ S_v
        dx, dxreg = x, xreg
        if order[1] > 0:
            dx    = _diff(dx, 1, order[1])
            dxreg = _diff(dxreg, 1, order[1])
        if period > 1 and seasonal[1] > 0:
            dx    = _diff(dx, period, seasonal[1])
            dxreg = _diff(dxreg, period, seasonal[1])
        if len(dx) > dxreg.shape[1]:
            coef_lm, se_lm, rank = _lm(dx, dxreg)
        else:
            rank = 0
        if rank == 0:
            coef_lm, se_lm, rank = _lm(x, xreg)
        isna   = np.isnan(x) | np.isnan(xreg).any(axis=1)
        n_used = int(np.sum(~isna)) - len(Delta)
        init0    = np.concatenate((init0, coef_lm))
        parscale = np.concatenate((parscale, 10 * se_lm))
    if n_used <= 0:
        raise PanelAutoError("too few non-missing observations")
    if init is not None:
        init = np.asarray(init, dtype=float).copy()
        if len(init) != len(init0):
            raise PanelAutoError("'init' is of the wrong length")
        isn = np.isnan(init)
        init[isn] = init0[isn]
        if method == "ML":
            if arma[0] > 0 and not _ar_check(init[:arma[0]]):
                raise PanelAutoError("non-stationary AR part")
            if arma[2] > 0 and not _ar_check(
                    init[arma[0] + arma[1]:arma[0] + arma[1] + arma[2]]):
                raise PanelAutoError("non-stationary seasonal AR part")
            if transform_pars:
                init = inv_trans(init, arma)
    else:
        init = init0.copy()
    coef = fixed.copy()
    pscale = parscale[mask]

    def _xr(par):
        return xreg @ par[narma:narma + ncxreg] if ncxreg > 0 else 0.0

    def arma_css(p):
        par = fixed.copy()
        par[mask] = p
        phi, theta = trans_pars(par, arma, False)
        xx = x - _xr(par)
        res = arima_css(xx, arma, phi, theta, ncond)
        return 0.5 * _rlog(res)

    base = {}

    def up_arima(phi, theta):
        # upARIMA() on a copy of the model of makeARIMA(), as R's copy
        # semantics give every call of armafn() a fresh state
        z = StateSpace({k: (v.copy() if isinstance(v, np.ndarray) else v)
                        for k, v in base.items()})
        p, q = len(phi), len(theta)
        z["phi"]   = phi
        z["theta"] = theta
        r = max(p, q + 1)
        if p > 0:
            z["T"][:p, 0] = phi
        if r > 1:
            z["Pn"][:r, :r] = get_q0(phi, theta)
        else:
            z["Pn"][0, 0] = 1.0 / (1 - phi[0] ** 2) if p > 0 else 1.0
        z["a"][:] = 0.0
        return z

    def arma_fn(p, trans):
        par = coef.copy()
        par[mask] = p
        phi, theta = trans_pars(par, arma, trans)
        try:
            z = up_arima(phi, theta)
        except Exception:
            return np.finfo(float).max
        xx  = x - _xr(par)
        ssq, sumlog, nu = arima_like(xx, z, 0, False)
        s2  = _rdiv(ssq, nu)          # R's division: 0/0 is NaN
        return 0.5 * (_rlog(s2) + _rdiv(sumlog, nu))

    if method == "CSS":
        if no_optim:
            res = dict(convergence=0, par=np.array([]),
                       value=arma_css(np.array([])))
        else:
            res = optim(init[mask], arma_css, method=optim_method,
                        hessian=True, parscale=pscale)
        if res["convergence"] > 0:
            warnings.warn("possible convergence problem: optim gave code = "
                          f"{res['convergence']}")
        coef[mask] = res["par"]
        phi, theta = trans_pars(coef, arma, False)
        mod = make_arima(phi, theta, Delta, kappa)
        xx  = x - _xr(coef)
        arima_like(xx, mod, 0, True)
        sigma2, resid = arima_css(xx, arma, phi, theta, ncond, True)
        var = np.zeros((0, 0)) if no_optim else                               \
              _solve_r(res["hessian"] * n_used)
    else:
        if method == "CSS-ML":
            if no_optim:
                res = dict(convergence=0, par=np.array([]),
                           value=arma_css(np.array([])))
            else:
                res = optim(init[mask], arma_css, method=optim_method,
                            hessian=False, parscale=pscale)
            if res["convergence"] == 0:
                init[mask] = res["par"]
            if arma[0] > 0 and not _ar_check(init[:arma[0]]):
                raise PanelAutoError("non-stationary AR part from CSS")
            if arma[2] > 0 and not _ar_check(
                    init[arma[0] + arma[1]:arma[0] + arma[1] + arma[2]]):
                raise PanelAutoError("non-stationary seasonal AR part from "
                                     "CSS")
            ncond = 0
        if transform_pars:
            init = inv_trans(init, arma)
            if arma[1] > 0:
                ind = slice(arma[0], arma[0] + arma[1])
                init[ind] = ma_invert(init[ind])
            if arma[3] > 0:
                s = sum(arma[:3])
                ind = slice(s, s + arma[3])
                init[ind] = ma_invert(init[ind])
        phi, theta = trans_pars(init, arma, transform_pars)
        base.update(make_arima(phi, theta, Delta, kappa))
        if no_optim:
            res = dict(convergence=0, par=np.array([]),
                       value=arma_fn(np.array([]), transform_pars))
        else:
            res = optim(init[mask], lambda p: arma_fn(p, transform_pars),
                        method=optim_method, hessian=True, parscale=pscale)
        if res["convergence"] > 0:
            warnings.warn("possible convergence problem: optim gave code = "
                          f"{res['convergence']}")
        coef[mask] = res["par"]
        if transform_pars:
            if arma[1] > 0:
                ind = np.arange(arma[0], arma[0] + arma[1])
                if mask[ind].all():
                    coef[ind] = ma_invert(coef[ind])
            if arma[3] > 0:
                s = sum(arma[:3])
                ind = np.arange(s, s + arma[3])
                if mask[ind].all():
                    coef[ind] = ma_invert(coef[ind])
            if np.any(coef[mask] != res["par"]):     # re-fit (maxit = 0)
                oldcode = res["convergence"]
                fn      = lambda p: arma_fn(p, True)
                res = dict(par=coef[mask].copy(), value=fn(coef[mask]),
                           convergence=oldcode,
                           hessian=optimhess(coef[mask], fn, pscale))
                coef[mask] = res["par"]
            A   = grad_trans(coef, arma)[np.ix_(mask, mask)]
            var = A.T @ _solve_r(res["hessian"] * n_used, A)
            coef = undo_pars(coef, arma)
        else:
            var = np.zeros((0, 0)) if no_optim else                           \
                  _solve_r(res["hessian"] * n_used)
        phi, theta = trans_pars(coef, arma, False)
        mod = make_arima(phi, theta, Delta, kappa)
        xx  = x - _xr(coef)
        ssq, sumlog, nu, resid = arima_like(xx, mod, 0, True)
        sigma2 = _rdiv(ssq, n_used)
    value = 2 * n_used * res["value"] + n_used + n_used * math.log(2 * math.pi)
    aic   = value + 2 * int(mask.sum()) + 2 if method != "CSS" else np.nan
    nm = [f"ar{i + 1}" for i in range(arma[0])] +                             \
         [f"ma{i + 1}" for i in range(arma[1])] +                             \
         [f"sar{i + 1}" for i in range(arma[2])] +                            \
         [f"sma{i + 1}" for i in range(arma[3])]
    if ncxreg > 0:
        nm += cn
        if not orig_xreg:
            ind = np.arange(narma, narma + ncxreg)
            coef[ind] = S_v @ coef[ind]
            A = np.eye(narma + ncxreg)
            A[np.ix_(ind, ind)] = S_v
            A = A[np.ix_(mask, mask)]
            var = A @ var @ A.T
    return ArimaFit(coef=coef, coef_names=nm, sigma2=sigma2, var_coef=var,
                    mask=mask, loglik=-0.5 * value, aic=aic, arma=arma,
                    residuals=resid, code=res["convergence"], n_cond=ncond,
                    nobs=n_used, model=mod, method=method)


def arima_string(fit: dict, padding: bool = False) -> str:
    """arima.string(): e.g. "ARIMA(2,1,1)(0,1,0)[12] with drift"."""
    a = fit["arma"]
    order = (a[0], a[5], a[1], a[2], a[6], a[3], a[4])
    m = order[6]
    s = f"ARIMA({order[0]},{order[1]},{order[2]})"
    if m > 1 and sum(order[3:6]) > 0:
        s += f"({order[3]},{order[4]},{order[5]})[{m}]"
    if padding and m > 1 and sum(order[3:6]) == 0:
        s += "         " + (" " if m <= 9 else ("  " if m <= 99 else "   "))
    names = fit.get("coef_names", [])
    xreg  = fit.get("xreg")
    if xreg is not None:
        if np.shape(xreg)[1] == 1 and "drift" in names:
            s += " with drift        "
        else:
            s = f"Regression with {s} errors"
    elif "constant" in names or "intercept" in names:
        s += " with non-zero mean"
    elif order[1] == 0 and order[4] == 0:
        s += " with zero mean    "
    else:
        s += "                   "
    return s if padding else s.rstrip()
