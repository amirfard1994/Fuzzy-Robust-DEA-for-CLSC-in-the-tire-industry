"""Stage 5: F&RDEA efficiency assessment of the redesign strategies (DMUs)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src')); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau
from dfrclsc.instance import load
from dfrclsc.evaluate import fuzzy_kpi_table
from dfrclsc.dea import frdea, crisp_ccr
from dfrclsc.data_io import ROOT
from configs import STRATEGIES

inst = load(os.path.join(ROOT, 'instances', 'ontario_2030.json'))
des = json.load(open(os.path.join(ROOT, 'results', 'case_designs.json')))
codes = []
seen = {}
for c, _, _ in STRATEGIES:
    if c not in des: continue
    key = json.dumps(des[c], sort_keys=True)
    if key in seen:            # identical designs are the same DMU; keep the first code only
        print(f'{c} duplicates {seen[key]} -> excluded from DEA'); continue
    seen[key] = c; codes.append(c)
VARIANT = sys.argv[1] if len(sys.argv) > 1 else 'cost'
# main variant ('cost'): shortfall valued with the model penalties (MCAD/yr), AR v_short >= v_cost
# variant 'kt': physical shortfall (kt/yr), AR v_short >= (psi_v/1000) v_cost
INPUTS = ['annual_cost', 'shortfall']   # MCAD/yr (fixed + operating, excl. penalties); shortfall (undesirable output treated as input)
OUTPUTS = ['served', 'recovered']        # kt/yr demand served; kt/yr material recovered (closed loop + secondary)
n, S = len(codes), len(inst['scenarios'])
XT = np.zeros((n, len(INPUTS), S, 3)); YT = np.zeros((n, len(OUTPUTS), S, 3))
p = np.array([s['prob'] for s in inst['scenarios']])
raw = []
for j, c in enumerate(codes):
    D = {k: {e: np.array(v) for e, v in des[c][k].items()} for k in des[c]}
    tab, fc = fuzzy_kpi_table(inst, D)
    for s, rec in enumerate(tab):
        XT[j, 0, s] = fc['total'] + np.array(rec['opcost'])
        XT[j, 1, s] = rec['short_cost'] if VARIANT == 'cost' else rec['short']
        YT[j, 0, s] = rec['served']
        YT[j, 1, s] = rec['recovered']
        raw.append(dict(code=c, scenario=rec['scenario'], fixed=fc['total'], **{k: rec[k] for k in ('opcost', 'tkm', 'served', 'collected', 'closed_loop', 'secondary')}))
pd.DataFrame(raw).to_json(os.path.join(ROOT, 'results', f"dea_data{'' if VARIANT == 'cost' else '_kt'}.json"), orient='records', indent=1)
alphas = (0.0, 0.25, 0.5, 0.75, 1.0)
# assurance region: one kt of shortfall is worth at least the uncollected-return penalty (MCAD/kt)
KAPPA = 1.0 if VARIANT == 'cost' else inst['cost']['pen_v'] / 1000.0
AR = [(1, 0, KAPPA)]
out = {}
for lam in (0.0, 0.5, 1.0):
    res, mid = frdea(XT, YT, p, alphas=alphas, lam=lam, ar=AR)
    out[lam] = (res, mid)
# crisp CCR on modal values of the mid scenario (DM-RM) and on expected values
Xc = XT[:, :, 4, 1]; Yc = YT[:, :, 4, 1]
ccr_nom = crisp_ccr(Xc, Yc, ar=AR)
Xe = (XT[:, :, :, 1] * p).sum(2); Ye = (YT[:, :, :, 1] * p).sum(2)
ccr_exp = crisp_ccr(Xe, Ye, ar=AR)
ccr_nom_free = crisp_ccr(Xc, Yc)
rows = []
for j, c in enumerate(codes):
    r = dict(code=c, CCR_nominal_noAR=ccr_nom_free[j], CCR_nominal=ccr_nom[j], CCR_expected=ccr_exp[j])
    for lam in out:
        res, mid = out[lam]
        for a in alphas:
            r[f'L{lam}_a{a}_EL'] = res[a][0][j]; r[f'L{lam}_a{a}_EU'] = res[a][1][j]
        r[f'L{lam}_index'] = mid[j]
    rows.append(r)
df = pd.DataFrame(rows)
for lam in out:
    df[f'L{lam}_rank'] = df[f'L{lam}_index'].rank(ascending=False, method='min').astype(int)
df['CCR_nominal_rank'] = df['CCR_nominal'].rank(ascending=False, method='min').astype(int)
df['CCR_expected_rank'] = df['CCR_expected'].rank(ascending=False, method='min').astype(int)
suf = '' if VARIANT == 'cost' else '_kt'
df.to_csv(os.path.join(ROOT, 'results', f'frdea_results{suf}.csv'), index=False)
corr = []
ref = df['L0.5_index']
for col in ['CCR_nominal', 'CCR_expected', 'L0.0_index', 'L1.0_index']:
    rho, _ = spearmanr(ref, df[col]); tau, _ = kendalltau(ref, df[col])
    corr.append(dict(compare=col, spearman=rho, kendall=tau, n_efficient=int((df[col] >= 1 - 1e-6).sum()) if 'CCR' in col else np.nan))
pd.DataFrame(corr).to_csv(os.path.join(ROOT, 'results', f'frdea_rank_correlation{suf}.csv'), index=False)
print(df[['code', 'CCR_nominal_noAR', 'CCR_nominal', 'CCR_expected', 'L0.0_index', 'L0.5_index', 'L1.0_index', 'L0.5_rank']].round(4).to_string())
print(pd.DataFrame(corr).round(3))
