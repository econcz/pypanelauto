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


def _dcstep(stx, fx, dx, sty, fy, dy, stp, fp, dp, brackt, lo, hi):
    # the safeguarded step of More and Thuente (1994)
    sgnd  = dp * math.copysign(1.0, dx)
    def cubic(fa, da, xa, clip=False):
        th = 3 * (fa - fp) / (stp - xa) + da + dp
        s  = max(abs(th), abs(da), abs(dp))
        g2 = (th / s) ** 2 - (da / s) * (dp / s)
        return th, s * math.sqrt(max(0.0, g2) if clip else g2)
    if fp > fx:
        th, g = cubic(fx, dx, stx)
        g     = -g if stp < stx else g
        r     = (g - dx + th) / (g - dx + g + dp)
        stpc  = stx + r * (stp - stx)
        stpq  = stx + dx / ((fx - fp) / (stp - stx) + dx) / 2 * (stp - stx)
        stpf  = stpc if abs(stpc - stx) < abs(stpq - stx) else                \
                stpc + (stpq - stpc) / 2
        brackt = True
    elif sgnd < 0:
        th, g = cubic(fx, dx, stx)
        g     = -g if stp > stx else g
        r     = (g - dp + th) / (g - dp + g + dx)
        stpc  = stp + r * (stx - stp)
        stpq  = stp + dp / (dp - dx) * (stx - stp)
        stpf  = stpc if abs(stpc - stp) > abs(stpq - stp) else stpq
        brackt = True
    elif abs(dp) < abs(dx):
        th, g = cubic(fx, dx, stx, True)
        g     = -g if stp > stx else g
        r     = (g - dp + th) / (g + (dx - dp) + g)
        if r < 0 and g != 0:
            stpc = stp + r * (stx - stp)
        else:
            stpc = hi if stp > stx else lo
        stpq  = stp + dp / (dp - dx) * (stx - stp)
        if brackt:
            stpf = stpc if abs(stpc - stp) < abs(stpq - stp) else stpq
            lim  = stp + 0.66 * (sty - stp)
            stpf = min(lim, stpf) if stp > stx else max(lim, stpf)
        else:
            stpf = stpc if abs(stpc - stp) > abs(stpq - stp) else stpq
            stpf = max(lo, min(hi, stpf))
    elif brackt:
        th, g = cubic(fy, dy, sty)
        g     = -g if stp > sty else g
        r     = (g - dp + th) / (g - dp + g + dy)
        stpf  = stp + r * (sty - stp)
    else:
        stpf  = hi if stp > stx else lo
    if fp > fx:
        sty, fy, dy = stp, fp, dp
    else:
        if sgnd < 0:
            sty, fy, dy = stx, fx, dx
        stx, fx, dx = stp, fp, dp
    return stx, fx, dx, sty, fy, dy, stpf, brackt


def lbfgsb(b, fn, lower, upper, maxit: int = 100, factr: float = 1e7,
           ndeps: float = 1e-3):
    """
    optim(method = "L-BFGS-B") of R with finite bounds and numerical
    derivatives, for a few parameters: the algorithm of Byrd, Lu, Nocedal and
    Zhu (1995, version of 1996) with the matrix B in dense form, the
    generalized Cauchy point, the subspace minimization and the line search
    of More and Thuente (1994).

    Returns
    -------
    par, value, convergence (0; 1: maxit reached; 52: abnormal end)
    """
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    x   = np.clip(np.asarray(b, dtype=float), lower, upper)
    n   = x.size
    eps = np.finfo(float).eps

    def value(p):
        f = float(fn(p.copy()))
        if not math.isfinite(f):
            raise FloatingPointError("L-BFGS-B needs finite values of 'fn'")
        return f

    def grad(p):
        g = np.empty(n)
        for i in range(n):
            q    = p.copy()
            up   = dn = ndeps
            q[i] = p[i] + ndeps
            if q[i] > upper[i]:
                q[i] = upper[i]
                up   = q[i] - p[i]
            v1   = float(fn(q.copy()))
            q[i] = p[i] - ndeps
            if q[i] < lower[i]:
                q[i] = lower[i]
                dn   = p[i] - q[i]
            v2   = float(fn(q.copy()))
            g[i] = (v1 - v2) / (up + dn)
            if not math.isfinite(g[i]):
                raise FloatingPointError("non-finite finite-difference value")
        return g

    def pgnorm(p, g):
        return max(abs(max(p[i] - upper[i], g[i]) if g[i] < 0 else
                       min(p[i] - lower[i], g[i])) for i in range(n))

    def bmat(pairs):
        # B from theta I and the last (at most five) pairs (s, y)
        if not pairs:
            return np.eye(n)
        s, v = pairs[-1]
        B    = np.eye(n) * ((v @ v) / (s @ v))
        for s, v in pairs:
            Bs = B @ s
            B  = B - np.outer(Bs, Bs) / (s @ Bs) + np.outer(v, v) / (s @ v)
        return B

    f = value(x)
    g = grad(x)
    if pgnorm(x, g) <= 0:
        return x, f, 0
    pairs, it = [], 0
    while True:
        # the generalized Cauchy point
        B     = bmat(pairs)
        d     = -g
        d[((x <= lower) & (d <= 0)) | ((x >= upper) & (d >= 0))] = 0.0
        free  = d != 0
        z     = x.copy()
        brk   = sorted(((upper[i] - x[i]) / d[i] if d[i] > 0 else
                        (lower[i] - x[i]) / d[i], i)
                       for i in range(n) if d[i] != 0)
        f1    = -(d @ d)
        f2    = d @ B @ d
        f2o   = f2
        told  = 0.0
        done  = not brk
        dtm   = 0.0 if done else -f1 / f2
        for k, (tj, i) in enumerate(brk):
            dt = tj - told
            if dtm < dt:
                break
            z       = z + dt * d
            z[i]    = upper[i] if d[i] > 0 else lower[i]
            d[i]    = 0.0
            free[i] = False
            told    = tj
            if k == len(brk) - 1:
                done = True
                break
            f1  = g @ d + (z - x) @ B @ d
            f2  = max(eps * f2o, d @ B @ d)
            dtm = -f1 / f2
        if not done:
            z = z + max(dtm, 0.0) * d
        # a variable with a zero gradient stays free
        free |= (g == 0) & (x > lower) & (x < upper)
        # the subspace minimization, cut at the first bound
        if free.any() and pairs:
            r  = -(g + B @ (z - x))[free]
            try:
                np.linalg.cholesky(B[np.ix_(free, free)])
                dz = np.linalg.solve(B[np.ix_(free, free)], r)
            except np.linalg.LinAlgError:
                pairs = []
                continue
            idx, a, ibd = np.nonzero(free)[0], 1.0, -1
            for j, i in enumerate(idx):
                if dz[j] == 0:
                    continue
                room = (lower[i] if dz[j] < 0 else upper[i]) - z[i]
                if room == 0:
                    t = 0.0
                elif abs(dz[j] * a) > abs(room):
                    t = room / dz[j]
                else:
                    t = a
                if t < a:
                    a, ibd = t, j
            for j, i in enumerate(idx):
                if j == ibd:
                    z[i] = upper[i] if dz[j] > 0 else lower[i]
                else:
                    z[i] = z[i] + a * dz[j]
        # the line search
        d    = z - x
        smax = 1.0
        if it > 0:
            smax = 1e10
            for i in range(n):
                if d[i] == 0:
                    continue
                room = (lower[i] if d[i] < 0 else upper[i]) - x[i]
                if room == 0:
                    smax = 0.0
                elif abs(d[i] * smax) > abs(room):
                    smax = room / d[i]
        x0, g0, f0 = x.copy(), g.copy(), f
        gd0  = g @ d
        stp  = 1.0
        ok   = gd0 < 0 and stp <= smax
        gd   = gd0
        if ok:
            brackt, stage = False, 1
            gtest  = 1e-3 * gd0
            width  = smax
            width1 = 2 * width
            stx = sty = 0.0
            fx = fy = f0
            gx = gy = gd0
            smin, stop = 0.0, stp + 4 * stp
            nfun = 0
            while True:
                nfun += 1
                if nfun - 1 >= 20:
                    ok = False
                    break
                x  = z.copy() if stp == 1 else stp * d + x0
                f  = value(x)
                g  = grad(x)
                gd = g @ d
                ftest = f0 + stp * gtest
                if stage == 1 and f <= ftest and gd >= 0:
                    stage = 2
                if (brackt and (stp <= smin or stp >= stop)) or               \
                   (brackt and stop - smin <= 0.1 * stop) or                  \
                   (stp == smax and f <= ftest and gd <= gtest) or            \
                   (stp == 0 and (f > ftest or gd >= gtest)) or               \
                   (f <= ftest and abs(gd) <= 0.9 * -gd0):
                    break
                sh = gtest if stage == 1 and f <= fx and f > ftest else 0.0
                stx0, sty0, stp0 = stx, sty, stp
                stx, fx, gx, sty, fy, gy, stp, brackt = _dcstep(
                    stx, fx - stx0 * sh, gx - sh, sty, fy - sty0 * sh,
                    gy - sh, stp0, f - stp0 * sh, gd - sh, brackt, smin, stop)
                fx, gx = fx + stx * sh, gx + sh
                fy, gy = fy + sty * sh, gy + sh
                if brackt:
                    if abs(sty - stx) >= 0.66 * width1:
                        stp = stx + 0.5 * (sty - stx)
                    width1 = width
                    width  = abs(sty - stx)
                    smin, stop = min(stx, sty), max(stx, sty)
                else:
                    smin = stp + 1.1 * (stp - stx)
                    stop = stp + 4 * (stp - stx)
                stp = min(max(stp, 0.0), smax)
                if brackt and (stp <= smin or stp >= stop or
                               stop - smin <= 0.1 * stop):
                    stp = stx
        if not ok:
            x, g, f = x0, g0, f0
            if not pairs:
                return x, f, 52
            pairs = []
            continue
        it += 1
        if it > maxit:
            return x, f, 1
        if pgnorm(x, g) <= 0 or f0 - f <= factr * eps * max(abs(f0), abs(f),
                                                            1.0):
            return x, f, 0
        s, v = stp * d, g - g0
        dr   = (gd - gd0) * stp
        if dr > eps * -gd0 * stp:
            pairs = (pairs + [(s, v)])[-5:]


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
