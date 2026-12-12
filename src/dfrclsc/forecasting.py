"""Stage 1 - data-driven prediction.
* Fuzzy possibilistic regression (FPR): Tanaka-type linear programme with symmetric TFN coefficients.
* ANFIS: first-order Takagi-Sugeno-Kang network with Gaussian MFs trained by the hybrid rule
  (least squares for consequents, gradient descent (Adam) for premise parameters).
* Seasonal AR baseline fitted by OLS."""
import numpy as np
from itertools import product
from scipy.optimize import linprog

# ----------------------------------------------------------------- utilities
def lag_matrix(y, lags):
    p = max(lags)
    X = np.column_stack([y[p - l:len(y) - l] for l in lags])
    return X, y[p:]

def metrics(y, yhat):
    e = y - yhat
    return dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))),
                MAPE=float(np.mean(np.abs(e / y)) * 100.0))

# ----------------------------------------------------------------- OLS
class OLS:
    def fit(self, X, y):
        A = np.column_stack([np.ones(len(X)), X])
        self.beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        return self
    def predict(self, X):
        return np.column_stack([np.ones(len(X)), X]) @ self.beta

# ----------------------------------------------------------------- FPR
class FuzzyPossibilisticRegression:
    """min sum_j s_j sum_i |x_ij|
       s.t. c'x_i + (1-h) s'|x_i| >= y_i ;  c'x_i - (1-h) s'|x_i| <= y_i ;  s >= 0.
    Output for x: TFN (c'x - s'|x|, c'x, c'x + s'|x|)."""
    def __init__(self, h=0.5):
        self.h = h
    def fit(self, X, y):
        A = np.column_stack([np.ones(len(X)), X]); n, p = A.shape; Aa = np.abs(A)
        cost = np.concatenate([np.zeros(p), Aa.sum(0)])
        k = 1.0 - self.h
        # -(c'x) - k s'|x| <= -y ;  c'x - k s'|x| <= y
        G = np.vstack([np.hstack([-A, -k * Aa]), np.hstack([A, -k * Aa])])
        b = np.concatenate([-y, y])
        bounds = [(None, None)] * p + [(0, None)] * p
        r = linprog(cost, A_ub=G, b_ub=b, bounds=bounds, method='highs')
        if r.status != 0:
            raise RuntimeError(r.message)
        self.c, self.s = r.x[:p], r.x[p:]
        return self
    def predict(self, X):
        A = np.column_stack([np.ones(len(X)), X])
        m = A @ self.c; w = np.abs(A) @ self.s
        return m - w, m, m + w
    def coverage(self, X, y):
        lo, m, hi = self.predict(X)
        k = 1.0 - self.h
        return float(np.mean((y >= m - k * (m - lo) - 1e-12) & (y <= m + k * (hi - m) + 1e-12)))

# ----------------------------------------------------------------- ANFIS
class ANFIS:
    def __init__(self, n_mf=2, epochs=400, lr=0.01, ridge=1e-6, seed=0, patience=60):
        self.n_mf, self.epochs, self.lr, self.ridge, self.seed, self.patience = n_mf, epochs, lr, ridge, seed, patience

    def _norm(self, X):
        return (X - self.mu_) / self.sd_

    def _firing(self, Z):
        """Rule firing strengths computed in the log domain; the normalised strengths
        are obtained with a log-sum-exp (softmax) step for numerical stability."""
        L = -0.5 * ((Z[:, :, None] - self.c) / self.sig) ** 2          # log membership (n, d, n_mf)
        LW = np.zeros((Z.shape[0], len(self.rules)))
        for r, rule in enumerate(self.rules):
            for d, m in enumerate(rule):
                LW[:, r] += L[:, d, m]
        mx = LW.max(1, keepdims=True)
        W = np.exp(LW - mx)                                              # scaled strengths
        Wn = W / W.sum(1, keepdims=True)
        return L, W, Wn

    def _design(self, Z, Wn):
        Ze = np.column_stack([Z, np.ones(len(Z))])  # (n, d+1)
        return (Wn[:, :, None] * Ze[:, None, :]).reshape(len(Z), -1)

    def _lse(self, Z, y, Wn):
        Phi = self._design(Z, Wn)
        P = Phi.T @ Phi + self.ridge * np.eye(Phi.shape[1])
        return np.linalg.solve(P, Phi.T @ y)

    def fit(self, X, y, Xv=None, yv=None):
        rng = np.random.default_rng(self.seed)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-12
        self.ymu_, self.ysd_ = y.mean(), y.std() + 1e-12
        Z = self._norm(X); t = (y - self.ymu_) / self.ysd_
        self.zmin_, self.zmax_ = Z.min(0), Z.max(0)
        d = X.shape[1]
        qs = np.linspace(0.15, 0.85, self.n_mf)
        self.c = np.array([np.quantile(Z[:, j], qs) for j in range(d)])
        self.sig = np.full((d, self.n_mf), 1.2 / max(self.n_mf - 1, 1))
        self.rules = list(product(range(self.n_mf), repeat=d))
        m1 = np.zeros_like(self.c); v1 = np.zeros_like(self.c)
        m2 = np.zeros_like(self.sig); v2 = np.zeros_like(self.sig)
        b1, b2, eps = 0.9, 0.999, 1e-8
        best = (np.inf, None); bad = 0; self.history = []
        for ep in range(1, self.epochs + 1):
            G, W, Wn = self._firing(Z)
            self.theta = self._lse(Z, t, Wn)
            Th = self.theta.reshape(len(self.rules), d + 1)
            Ze = np.column_stack([Z, np.ones(len(Z))])
            f = Ze @ Th.T                       # rule outputs (n, R)
            out = (Wn * f).sum(1)
            e = out - t                         # dL/dout (L = 0.5 mean e^2)
            # d out / d W_r = (f_r - out) / sum W
            dW = e[:, None] * (f - out[:, None]) / (W.sum(1, keepdims=True) + 1e-300)
            gc = np.zeros_like(self.c); gs = np.zeros_like(self.sig)
            for r, rule in enumerate(self.rules):
                for dd, m in enumerate(rule):
                    zz = Z[:, dd]; cc = self.c[dd, m]; ss = self.sig[dd, m]
                    common = dW[:, r] * W[:, r]
                    gc[dd, m] += np.mean(common * (zz - cc) / ss ** 2)
                    gs[dd, m] += np.mean(common * (zz - cc) ** 2 / ss ** 3)
            m1 = b1 * m1 + (1 - b1) * gc; v1 = b2 * v1 + (1 - b2) * gc ** 2
            m2 = b1 * m2 + (1 - b1) * gs; v2 = b2 * v2 + (1 - b2) * gs ** 2
            self.c -= self.lr * (m1 / (1 - b1 ** ep)) / (np.sqrt(v1 / (1 - b2 ** ep)) + eps)
            self.sig -= self.lr * (m2 / (1 - b1 ** ep)) / (np.sqrt(v2 / (1 - b2 ** ep)) + eps)
            self.sig = np.maximum(self.sig, 0.05)
            tr = float(np.sqrt(np.mean(e ** 2))) * self.ysd_
            if Xv is not None:
                vr = metrics(yv, self.predict(Xv))['RMSE']
                self.history.append((ep, tr, vr))
                if vr < best[0] - 1e-9:
                    best = (vr, (self.c.copy(), self.sig.copy(), self.theta.copy())); bad = 0
                else:
                    bad += 1
                    if bad > self.patience:
                        break
            else:
                self.history.append((ep, tr, np.nan))
        if best[1] is not None:
            self.c, self.sig, self.theta = best[1]
        return self

    def predict(self, X):
        Z = np.clip(self._norm(X), self.zmin_, self.zmax_)   # no extrapolation beyond training range
        _, _, Wn = self._firing(Z)
        return self._design(Z, Wn) @ self.theta * self.ysd_ + self.ymu_

# ----------------------------------------------------------------- recursive forecasting
def recursive(model_predict, hist, lags, steps):
    y = list(hist)
    for _ in range(steps):
        x = np.array([[y[-l] for l in lags]])
        y.append(float(model_predict(x)[0]))
    return np.array(y[len(hist):])

def recursive_fpr_interval(fpr, hist, lags, steps):
    """Interval (alpha=0 cut) propagation of the FPR forecast through the recursion
    using interval arithmetic on the lagged values."""
    lo = list(hist); hi = list(hist); mid = list(hist)
    c0, c = fpr.c[0], fpr.c[1:]; s0, s = fpr.s[0], fpr.s[1:]
    for _ in range(steps):
        xl = np.array([lo[-l] for l in lags]); xh = np.array([hi[-l] for l in lags]); xm = np.array([mid[-l] for l in lags])
        cl = c0 + np.sum(np.minimum(c * xl, c * xh)); ch = c0 + np.sum(np.maximum(c * xl, c * xh))
        ax = np.maximum(np.abs(xl), np.abs(xh))
        w = s0 + np.sum(s * ax)
        lo.append(cl - w); hi.append(ch + w); mid.append(c0 + c @ xm)
    n = len(hist)
    return np.array(lo[n:]), np.array(mid[n:]), np.array(hi[n:])
