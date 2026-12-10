import math
import numpy as np

# R's optim() (src/appl/optim.c, src/library/stats/src/optim.c): the BFGS
# variable-metric method (vmmin), the Nelder-Mead simplex (nmmin), the
# central-difference gradient of fmingr() and the Hessian of optimhess(),
# ported line by line so that the iterates are the same as in R.

DBL_EPS  = np.finfo(float).eps
STEPREDN = 0.2
ACCTOL   = 0.0001
RELTEST  = 10.0
BIG      = 1.0e+35


class OptimResult(dict):
    """
    Result of `optim()`: `par`, `value`, `convergence` (0 or 1, 10 for a
    degenerate Nelder-Mead simplex), `fncount`, `grcount` and, if requested,
    `hessian`.
    """
    __getattr__ = dict.get


def _objective(fn, parscale):
    # fminfn(): the objective at p * parscale
    def f(p):
        return float(fn(p * parscale))
    return f


def _gradient(fn, parscale, ndeps):
    # fmingr(): central differences with steps ndeps on the scaled parameters
    def g(p):
        df = np.empty(p.size)
        x  = p * parscale
        for i in range(p.size):
            eps   = ndeps[i]
            x1    = x.copy()
            x1[i] = (p[i] + eps) * parscale[i]
            val1  = float(fn(x1))
            x2    = x.copy()
            x2[i] = (p[i] - eps) * parscale[i]
            val2  = float(fn(x2))
            df[i] = (val1 - val2) / (2 * eps)
            if not math.isfinite(df[i]):
                raise FloatingPointError(
                    f"non-finite finite-difference value [{i + 1}]")
        return df
    return g


def vmmin(b: np.ndarray, fminfn, fmingr, maxit: int = 100,
          abstol: float = -math.inf, reltol: float = math.sqrt(DBL_EPS)):
    """
    BFGS variable-metric minimizer of R (J. C. Nash, Compact Numerical
    Methods for Computers, 2nd ed., re-crafted by B. D. Ripley).

    Returns (b, Fmin, fail, fncount, grcount); b is the minimizer.
    """
    b = np.array(b, dtype=float)
    n = b.size
    if maxit <= 0:
        return b, fminfn(b), 0, 0, 0
    f = fminfn(b)
    if not math.isfinite(f):
        raise FloatingPointError("initial value in 'vmmin' is not finite")
    Fmin      = f
    funcount  = gradcount = 1
    g         = fmingr(b)
    it        = 1
    ilast     = gradcount
    B         = np.zeros((n, n))
    t         = np.zeros(n)
    X         = np.zeros(n)
    c         = np.zeros(n)
    count     = 0
    while True:
        if ilast == gradcount:
            B[:, :] = 0.0
            np.fill_diagonal(B, 1.0)
        X[:] = b
        c[:] = g
        gradproj = 0.0
        for i in range(n):
            s = 0.0
            for j in range(i + 1):
                s -= B[i, j] * g[j]
            for j in range(i + 1, n):
                s -= B[j, i] * g[j]
            t[i]      = s
            gradproj += s * g[i]
        if gradproj < 0.0:                          # downhill direction
            steplength = 1.0
            accpoint   = False
            while True:
                count = 0
                for i in range(n):
                    b[i] = X[i] + steplength * t[i]
                    if RELTEST + X[i] == RELTEST + b[i]:
                        count += 1
                if count < n:
                    f         = fminfn(b)
                    funcount += 1
                    accpoint  = math.isfinite(f) and                           \
                                f <= Fmin + gradproj * steplength * ACCTOL
                    if not accpoint:
                        steplength *= STEPREDN
                if count == n or accpoint:
                    break
            enough = (f > abstol) and                                          \
                     abs(f - Fmin) > reltol * (abs(Fmin) + reltol)
            if not enough:                          # small or no change
                count = n
                Fmin  = f
            if count < n:                           # making progress
                Fmin       = f
                g          = fmingr(b)
                gradcount += 1
                it        += 1
                D1 = 0.0
                for i in range(n):
                    t[i] = steplength * t[i]
                    c[i] = g[i] - c[i]
                    D1  += t[i] * c[i]
                if D1 > 0:
                    D2 = 0.0
                    for i in range(n):
                        s = 0.0
                        for j in range(i + 1):
                            s += B[i, j] * c[j]
                        for j in range(i + 1, n):
                            s += B[j, i] * c[j]
                        X[i] = s
                        D2  += s * c[i]
                    D2 = 1.0 + D2 / D1
                    for i in range(n):
                        for j in range(i + 1):
                            B[i, j] += (D2 * t[i] * t[j]
                                        - X[i] * t[j] - t[i] * X[j]) / D1
                else:                               # D1 < 0
                    ilast = gradcount
            else:                                   # no progress
                if ilast < gradcount:
                    count = 0
                    ilast = gradcount
        else:                                       # uphill search
            count = 0
            if ilast == gradcount:
                count = n
            else:
                ilast = gradcount
        if it >= maxit:
            break
        if gradcount - ilast > 2 * n:
            ilast = gradcount                       # periodic restart
        if count == n and ilast == gradcount:
            break
    fail = 0 if it < maxit else 1
    return b, Fmin, fail, funcount, gradcount


def nmmin(Bvec: np.ndarray, fminfn, maxit: int = 500,
          abstol: float = -math.inf, intol: float = math.sqrt(DBL_EPS),
          alpha: float = 1.0, bet: float = 0.5, gamm: float = 2.0):
    """
    Nelder-Mead simplex minimizer of R (J. C. Nash, re-crafted by
    B. D. Ripley).

    Returns (X, Fmin, fail, fncount); X is the minimizer.
    """
    Bvec = np.array(Bvec, dtype=float)
    n    = Bvec.size
    if maxit <= 0:
        return Bvec, fminfn(Bvec), 0, 0
    P    = np.zeros((n + 1, n + 2))
    fail = 0
    f    = fminfn(Bvec)
    if not math.isfinite(f):
        raise FloatingPointError(
            "function cannot be evaluated at initial parameters")
    funcount = 1
    convtol  = intol * (abs(f) + intol)
    n1       = n + 1
    C        = n + 2
    P[n1 - 1, 0] = f
    P[:n, 0]     = Bvec
    L    = 1
    size = 0.0
    step = 0.0
    for i in range(n):
        if 0.1 * abs(Bvec[i]) > step:
            step = 0.1 * abs(Bvec[i])
    if step == 0.0:
        step = 0.1
    for j in range(2, n1 + 1):
        P[:n, j - 1] = Bvec
        trystep = step
        while P[j - 2, j - 1] == Bvec[j - 2]:
            P[j - 2, j - 1] = Bvec[j - 2] + trystep
            trystep *= 10
        size += trystep
    oldsize  = size
    calcvert = True
    while True:
        if calcvert:
            for j in range(n1):
                if j + 1 != L:
                    Bvec[:] = P[:n, j]
                    f = fminfn(Bvec)
                    if not math.isfinite(f):
                        f = BIG
                    funcount += 1
                    P[n1 - 1, j] = f
            calcvert = False
        VL = P[n1 - 1, L - 1]
        VH = VL
        H  = L
        for j in range(1, n1 + 1):
            if j != L:
                f = P[n1 - 1, j - 1]
                if f < VL:
                    L  = j
                    VL = f
                if f > VH:
                    H  = j
                    VH = f
        if VH <= VL + convtol or VL <= abstol:
            break
        for i in range(n):
            temp = -P[i, H - 1]
            for j in range(n1):
                temp += P[i, j]
            P[i, C - 1] = temp / n
        for i in range(n):
            Bvec[i] = (1.0 + alpha) * P[i, C - 1] - alpha * P[i, H - 1]
        f = fminfn(Bvec)
        if not math.isfinite(f):
            f = BIG
        funcount += 1
        VR = f
        if VR < VL:
            P[n1 - 1, C - 1] = f
            for i in range(n):
                f           = gamm * Bvec[i] + (1 - gamm) * P[i, C - 1]
                P[i, C - 1] = Bvec[i]
                Bvec[i]     = f
            f = fminfn(Bvec)
            if not math.isfinite(f):
                f = BIG
            funcount += 1
            if f < VR:
                P[:n, H - 1]     = Bvec
                P[n1 - 1, H - 1] = f
            else:
                P[:n, H - 1]     = P[:n, C - 1]
                P[n1 - 1, H - 1] = VR
        else:
            if VR < VH:
                P[:n, H - 1]     = Bvec
                P[n1 - 1, H - 1] = VR
            for i in range(n):
                Bvec[i] = (1 - bet) * P[i, H - 1] + bet * P[i, C - 1]
            f = fminfn(Bvec)
            if not math.isfinite(f):
                f = BIG
            funcount += 1
            if f < P[n1 - 1, H - 1]:
                P[:n, H - 1]     = Bvec
                P[n1 - 1, H - 1] = f
            elif VR >= VH:                          # shrink
                calcvert = True
                size     = 0.0
                for j in range(n1):
                    if j + 1 != L:
                        for i in range(n):
                            P[i, j] = bet * (P[i, j] - P[i, L - 1])        \
                                      + P[i, L - 1]
                            size   += abs(P[i, j] - P[i, L - 1])
                if size < oldsize:
                    oldsize = size
                else:
                    fail = 10
                    break
        if funcount > maxit:
            break
    Fmin = P[n1 - 1, L - 1]
    X    = P[:n, L - 1].copy()
    if funcount > maxit:
        fail = 1
    return X, Fmin, fail, funcount


def optimhess(par: np.ndarray, fn, parscale: np.ndarray | None = None,
              ndeps: np.ndarray | None = None) -> np.ndarray:
    """
    Numerical Hessian of R's optimhess(): central differences of the
    numerical gradient, symmetrized.
    """
    par      = np.asarray(par, dtype=float)
    npar     = par.size
    parscale = np.ones(npar) if parscale is None else np.asarray(parscale, float)
    ndeps    = np.full(npar, 1e-3) if ndeps is None else np.asarray(ndeps, float)
    gr       = _gradient(fn, parscale, ndeps)
    dpar     = par / parscale
    ans      = np.empty((npar, npar))
    for i in range(npar):
        eps      = ndeps[i] / parscale[i]
        dpar[i] += eps
        df1      = gr(dpar)
        dpar[i] -= 2 * eps
        df2      = gr(dpar)
        for j in range(npar):
            ans[i, j] = (df1[j] - df2[j]) /                                   \
                        (2 * eps * parscale[i] * parscale[j])
        dpar[i] += eps
    for i in range(npar):
        for j in range(i):
            tmp = 0.5 * (ans[i, j] + ans[j, i])
            ans[i, j] = ans[j, i] = tmp
    return ans


def optim(par, fn, method: str = "BFGS", hessian: bool = False,
          maxit: int | None = None, parscale=None, ndeps=None,
          reltol: float = math.sqrt(DBL_EPS),
          abstol: float = -math.inf) -> OptimResult:
    """
    R's optim() for the methods "BFGS" and "Nelder-Mead" with numerical
    gradients (fnscale 1).

    Parameters
    ----------
    par : array_like
        Starting values.
    fn : callable
        Objective, a function of a NumPy array returning a float.
    method : {"BFGS", "Nelder-Mead"}
        Minimizer.
    hessian : bool
        Also compute the Hessian at the solution (R's optimhess()).
    maxit : int, optional
        Maximum number of iterations (BFGS, default 100) or function
        evaluations (Nelder-Mead, default 500).
    parscale, ndeps : array_like, optional
        Parameter scaling and steps of the numerical gradient (default 1
        and 1e-3).
    """
    par      = np.asarray(par, dtype=float).copy()
    npar     = par.size
    parscale = np.ones(npar) if parscale is None else np.asarray(parscale, float)
    ndeps    = np.full(npar, 1e-3) if ndeps is None else np.asarray(ndeps, float)
    fminfn   = _objective(fn, parscale)
    dpar     = par / parscale
    res      = OptimResult()
    if method == "BFGS":
        fmingr = _gradient(fn, parscale, ndeps)
        dpar, val, fail, fc, gc = vmmin(dpar, fminfn, fmingr,
                                        100 if maxit is None else maxit,
                                        abstol, reltol)
        res.update(par=dpar * parscale, value=val, convergence=fail,
                   fncount=fc, grcount=gc)
    elif method == "Nelder-Mead":
        dpar, val, fail, fc = nmmin(dpar, fminfn,
                                    500 if maxit is None else maxit,
                                    abstol, reltol)
        res.update(par=dpar * parscale, value=val, convergence=fail,
                   fncount=fc, grcount=None)
    else:
        raise ValueError("method must be 'BFGS' or 'Nelder-Mead'")
    if hessian:
        res["hessian"] = optimhess(res["par"], fn, parscale, ndeps)
    return res
