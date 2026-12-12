"""Stage 1: data-driven prediction of the demand growth (fuzzy) from public monthly data.
Outputs: results/tables/forecast_accuracy.csv, results/forecast_path.csv,
         data/processed/demand_growth_tfn.json, results/figures/fig_forecast.pdf"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from dfrclsc.data_io import load_real_sales, ROOT
from dfrclsc.forecasting import (lag_matrix, metrics, OLS, FuzzyPossibilisticRegression, ANFIS)

LAGS = [1, 2, 3, 12]
H_LEVEL = 0.0           # FPR h-level (support of the fuzzy output covers all training data)
DESIGN_YEAR, BASE_YEAR = 2030, 2025
EXCLUDE = ('2020-03-01', '2021-12-01')   # pandemic disruption window (excluded when re-fitting for planning)

df = load_real_sales(); y = df['y'].values; dates = df.index
z = y[12:] - y[:-12]; dz = dates[12:]
X, t = lag_matrix(z, LAGS); p = max(LAGS); d = dz[p:]
ybase = y[12 + p:] - z[p:]; ylev = y[12 + p:]
tr = d < '2016-01-01'; va = (d >= '2016-01-01') & (d < '2020-01-01')
te = d >= '2020-01-01'; te2 = d >= '2022-01-01'

# ---------------- model selection on the validation window (2016-2019)
grid = [(n, r, lr) for n in (2,) for r in (1e-3, 1e-1, 1.0) for lr in (0.005, 0.02)]
best = None
for n, r, lr in grid:
    a = ANFIS(n_mf=n, epochs=600, lr=lr, ridge=r, seed=0).fit(X[tr], t[tr], X[va], t[va])
    v = metrics(t[va], a.predict(X[va]))['RMSE']
    if best is None or v < best[0]:
        best = (v, (n, r, lr))
n_mf, ridge, lr = best[1]
trv = tr | va
anfis = ANFIS(n_mf=n_mf, epochs=600, lr=lr, ridge=ridge, seed=0).fit(X[tr], t[tr], X[va], t[va])
ols = OLS().fit(X[trv], t[trv])
fpr = FuzzyPossibilisticRegression(h=H_LEVEL).fit(X[trv], t[trv])

def level(zhat, m):
    return np.exp(ybase[m] + zhat)

rows = []
preds = {}
for name, f in [('Seasonal naive', lambda Xm: np.zeros(len(Xm))),
                ('Seasonal AR (OLS)', ols.predict),
                ('FPR (centre)', lambda Xm: fpr.predict(Xm)[1]),
                ('ANFIS', anfis.predict),
                ('Hybrid FPR-ANFIS', lambda Xm: 0.5 * (fpr.predict(Xm)[1] + anfis.predict(Xm)))]:
    for wname, m in [('2020-01 to 2026-09', te), ('2022-01 to 2026-09', te2)]:
        r = metrics(np.exp(ylev[m]), level(f(X[m]), m)); r.update(model=name, window=wname); rows.append(r)
    preds[name] = level(f(X[te]), te)
lo, mid, hi = fpr.predict(X[te])
cover = float(np.mean((t[te] >= lo) & (t[te] <= hi)))
cover2 = float(np.mean((t[te2] >= fpr.predict(X[te2])[0]) & (t[te2] <= fpr.predict(X[te2])[2])))
acc = pd.DataFrame(rows)[['model', 'window', 'RMSE', 'MAE', 'MAPE']]
os.makedirs(os.path.join(ROOT, 'results', 'tables'), exist_ok=True)
acc.to_csv(os.path.join(ROOT, 'results', 'tables', 'forecast_accuracy.csv'), index=False)

# ---------------- re-fit on all data except the pandemic window, then forecast to the design year
keep = ~((d >= EXCLUDE[0]) & (d <= EXCLUDE[1]))
anfis_f = ANFIS(n_mf=n_mf, epochs=600, lr=lr, ridge=ridge, seed=0).fit(X[keep & (d < '2023-01-01')], t[keep & (d < '2023-01-01')],
                                                                      X[d >= '2023-01-01'], t[d >= '2023-01-01'])
fpr_f = FuzzyPossibilisticRegression(h=H_LEVEL).fit(X[keep], t[keep])
zs = list(z); zd = list(dz)
last = dz[-1]
fut = pd.date_range(last + pd.offsets.MonthBegin(1), f'{DESIGN_YEAR}-12-01', freq='MS')
zc, zl, zu = [], [], []
for dt in fut:
    x = np.array([[zs[-l] for l in LAGS]])
    a = float(anfis_f.predict(x)[0]); l_, m_, u_ = (float(v[0]) for v in fpr_f.predict(x))
    c = 0.5 * (a + m_)                     # hybrid centre
    zc.append(c); zl.append(c - (m_ - l_)); zu.append(c + (u_ - m_))
    zs.append(c); zd.append(dt)
path = pd.DataFrame({'date': fut, 'z_centre': zc, 'z_low': zl, 'z_high': zu})
path.to_csv(os.path.join(ROOT, 'results', 'forecast_path.csv'), index=False)

# annual growth: ln(A_y / A_{y-1}) approximated by the mean YoY log growth over the months of y
zser = pd.Series(np.concatenate([z, np.array(zc)]), index=list(dz) + list(fut))
wl = pd.Series(np.concatenate([np.zeros(len(z)), np.array(zc) - np.array(zl)]), index=zser.index)
wu = pd.Series(np.concatenate([np.zeros(len(z)), np.array(zu) - np.array(zc)]), index=zser.index)
yrs = range(BASE_YEAR + 1, DESIGN_YEAR + 1)
gC = sum(zser[str(yy)].mean() for yy in yrs)
gL = gC - sum(wl[str(yy)].mean() for yy in yrs)
gU = gC + sum(wu[str(yy)].mean() for yy in yrs)
tfn = dict(G_low=float(np.exp(gL)), G_mode=float(np.exp(gC)), G_high=float(np.exp(gU)),
           base_year=BASE_YEAR, design_year=DESIGN_YEAR, lags=LAGS, h=H_LEVEL,
           anfis=dict(n_mf=n_mf, ridge=ridge, lr=lr, rules=len(anfis.rules)),
           fpr_centre=fpr_f.c.tolist(), fpr_spread=fpr_f.s.tolist(),
           test_coverage_2020_2026=cover, test_coverage_2022_2026=cover2,
           annual_centre_growth={str(yy): float(zser[str(yy)].mean()) for yy in yrs})
os.makedirs(os.path.join(ROOT, 'data', 'processed'), exist_ok=True)
json.dump(tfn, open(os.path.join(ROOT, 'data', 'processed', 'demand_growth_tfn.json'), 'w'), indent=2)
print(acc.round(3).to_string()); print(json.dumps(tfn, indent=1))

# ---------------- figure
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
dd = d[te]
ax[0].plot(dd, np.exp(ylev[te]), 'k-', lw=1.3, label='Observed')
ax[0].plot(dd, preds['Seasonal AR (OLS)'], ':', color='0.45', lw=1, label='Seasonal AR')
ax[0].plot(dd, preds['ANFIS'], '-', color='#1f77b4', lw=1, label='ANFIS')
ax[0].fill_between(dd, np.exp(ybase[te] + lo), np.exp(ybase[te] + hi), color='#ff7f0e', alpha=0.25, label='FPR support')
ax[0].set_ylabel('Real sales index'); ax[0].set_title('(a) One-step-ahead test window'); ax[0].legend(fontsize=7, ncol=2)
hist_z = pd.Series(z, index=dz)['2015':]
ax[1].plot(hist_z.index, hist_z.values * 100, 'k-', lw=1, label='Observed YoY growth')
ax[1].plot(fut, np.array(zc) * 100, '-', color='#1f77b4', lw=1.2, label='Hybrid centre')
ax[1].fill_between(fut, np.array(zl) * 100, np.array(zu) * 100, color='#ff7f0e', alpha=0.25, label='Fuzzy support')
ax[1].axvspan(pd.Timestamp(EXCLUDE[0]), pd.Timestamp(EXCLUDE[1]), color='0.9', label='Excluded in re-fit')
ax[1].set_ylabel('YoY log growth (%)'); ax[1].set_title('(b) Planning forecast to 2030'); ax[1].legend(fontsize=7)
for a_ in ax: a_.tick_params(labelsize=8)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'results', 'figures', 'fig_forecast.pdf')); fig.savefig(os.path.join(ROOT, 'results', 'figures', 'fig_forecast.png'), dpi=150)
