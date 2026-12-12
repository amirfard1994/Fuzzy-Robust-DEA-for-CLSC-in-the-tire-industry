"""Fuzzy and robust DEA (F&RDEA) for ranking CLSC redesign plans (DMUs).

Data: for DMU j, scenario s, input i and output r, triangular fuzzy numbers
      x~_ijs = (x1,x2,x3), y~_rjs = (y1,y2,y3); scenario probabilities p_s.
For an alpha-cut, the efficiency of DMU o is bounded following Kao and Liu (2000):
  upper bound: o at its most favourable end (inputs low, outputs high), the other DMUs at
               their least favourable end;   lower bound: the reverse.
Each bound solves the scenario-based robust CCR multiplier model
  max  sum_s p_s xi_s - lam * sum_s p_s theta_s
  s.t. xi_s = sum_r u_r y_ros                                    (virtual output in scenario s)
       sum_s p_s sum_i v_i x_ios = 1                             (expected virtual input)
       sum_r u_r y_rjs - sum_i v_i x_ijs <= 0      for all j, s  (scenario-wise frontier)
       theta_s >= sum_s' p_s' xi_s' - xi_s ,  theta_s >= 0       (downside semi-deviation)
       u_r, v_i >= eps.
Optional assurance-region constraints v_i1 >= kappa v_i2 bound the trade-off between inputs.
lam = 0 gives the expected-value fuzzy CCR model; with a single scenario and alpha = 1 it is
the classical CCR model (Charnes, Cooper and Rhodes, 1978)."""
import numpy as np
from scipy.optimize import linprog


def alpha_bounds(T, alpha):
    """T[..., 3] TFN array -> (lower, upper) arrays of the alpha-cut."""
    lo = T[..., 0] + alpha * (T[..., 1] - T[..., 0])
    hi = T[..., 2] - alpha * (T[..., 2] - T[..., 1])
    return lo, hi


def robust_ccr(Xo, Yo, X, Y, p, lam=0.0, eps=1e-6, ar=()):
    """Xo: (m,S) inputs of the evaluated DMU, Yo: (q,S) outputs; X: (n,m,S), Y: (n,q,S) all DMUs
    (with the evaluated DMU's row replaced by Xo, Yo by the caller).  Returns the score and weights."""
    n, m, S = X.shape; q = Y.shape[1]
    # variables: u (q), v (m), xi (S), theta (S)
    nv = q + m + 2 * S
    c = np.zeros(nv)
    c[q + m:q + m + S] = -p
    c[q + m + S:] = lam * p
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for j in range(n):
        for s in range(S):
            row = np.zeros(nv); row[:q] = Y[j, :, s]; row[q:q + m] = -X[j, :, s]
            A_ub.append(row); b_ub.append(0.0)
    for s in range(S):
        row = np.zeros(nv); row[:q] = -Yo[:, s]; row[q + m + s] = 1.0      # xi_s = u'y_os
        A_eq.append(row); b_eq.append(0.0)
        row = np.zeros(nv); row[q + m:q + m + S] = p; row[q + m + s] -= 1.0; row[q + m + S + s] = -1.0
        A_ub.append(row); b_ub.append(0.0)                                  # sum p xi - xi_s - theta_s <= 0
    row = np.zeros(nv); row[q:q + m] = (Xo * p[None, :]).sum(1)
    A_eq.append(row); b_eq.append(1.0)
    for (i1, i2, kappa) in ar:          # assurance region on input weights: v_i1 >= kappa * v_i2
        row = np.zeros(nv); row[q + i1] = -1.0; row[q + i2] = kappa
        A_ub.append(row); b_ub.append(0.0)
    bounds = [(eps, None)] * (q + m) + [(None, None)] * S + [(0, None)] * S
    r = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=np.array(A_eq), b_eq=np.array(b_eq),
                bounds=bounds, method='highs')
    if r.status != 0:
        return np.nan, None
    return float(-r.fun), dict(u=r.x[:q], v=r.x[q:q + m], xi=r.x[q + m:q + m + S], theta=r.x[q + m + S:])


def frdea(XT, YT, p, alphas=(0.0, 0.25, 0.5, 0.75, 1.0), lam=0.5, eps=1e-6, ar=()):
    """XT: (n, m, S, 3) fuzzy-scenario inputs; YT: (n, q, S, 3) outputs.
    Returns dict alpha -> (EL, EU) arrays of length n, plus ranking index."""
    n = XT.shape[0]
    res = {}
    for a in alphas:
        xl, xu = alpha_bounds(XT, a); yl, yu = alpha_bounds(YT, a)
        EL, EU = np.zeros(n), np.zeros(n)
        for o in range(n):
            # upper bound: o favourable, others unfavourable
            X = xu.copy(); Y = yl.copy(); X[o] = xl[o]; Y[o] = yu[o]
            EU[o], _ = robust_ccr(xl[o], yu[o], X, Y, p, lam, eps, ar)
            X = xl.copy(); Y = yu.copy(); X[o] = xu[o]; Y[o] = yl[o]
            EL[o], _ = robust_ccr(xu[o], yl[o], X, Y, p, lam, eps, ar)
        res[a] = (EL, EU)
    mid = np.mean([0.5 * (res[a][0] + res[a][1]) for a in alphas], axis=0)
    return res, mid


def crisp_ccr(X, Y, eps=1e-6, ar=()):
    """Classical input-oriented CCR multiplier model. X: (n,m), Y: (n,q)."""
    n, m = X.shape
    out = np.zeros(n)
    for o in range(n):
        e, _ = robust_ccr(X[o][:, None], Y[o][:, None], X[:, :, None], Y[:, :, None], np.array([1.0]), 0.0, eps, ar)
        out[o] = e
    return out
