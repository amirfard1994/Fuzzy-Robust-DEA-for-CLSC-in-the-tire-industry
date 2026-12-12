"""One-at-a-time sensitivity analysis of the fuzzy robust redesign (case study, exact HiGHS)."""
import sys, os, copy, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from dfrclsc.instance import load
from dfrclsc.model import default_cfg, solve_exact, fixed_cost, kpis
from dfrclsc.data_io import ROOT

base = load(os.path.join(ROOT, 'instances', 'ontario_2030.json'))

def variant(param, val):
    inst = copy.deepcopy(base); cfg = default_cfg()
    if param in ('lam', 'eta', 'omega'):
        cfg[param] = val
    elif param == 'beta_crumb':
        inst['beta'][1] = val
    elif param == 'pen_v':
        inst['cost']['pen_v'] = val
    elif param == 'reconfig_cost':
        for e in ('M', 'R'):
            inst['mode_cost'][e] = [[c * val for c in row] for row in inst['mode_cost'][e]]
    elif param == 'expansion_cost':
        for e in inst['modules']:
            for row in inst['modules'][e]:
                for m in row: m['cost'] *= val
    elif param == 'demand_shift':
        for s in inst['scenarios']:
            s['D'] = [[d * val for d in dk] for dk in s['D']]
    return inst, cfg

GRID = [('lam', [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]), ('eta', [0.5, 0.65, 0.8, 0.9, 0.95]),
        ('omega', [0.5, 1.0, 2.0]), ('beta_crumb', [0.15, 0.30, 0.45]), ('pen_v', [750.0, 1500.0, 3000.0]),
        ('reconfig_cost', [0.5, 1.0, 2.0, 4.0]), ('expansion_cost', [0.5, 1.0, 2.0]), ('demand_shift', [0.9, 1.0, 1.1])]
rows = []
done = {}
for param, vals in GRID:
    for v in vals:
        inst, cfg = variant(param, v)
        r = solve_exact(inst, cfg, time_limit=900, gap=1e-4)
        D = r['design']; fc = fixed_cost(inst, D)
        K = kpis(inst, r['meta'], r['x']); p = np.array([k['prob'] for k in K])
        rows.append(dict(param=param, value=v, obj=r['obj'], gap=r['gap'], time=r['time'], fixed=fc['total'],
                         expansion=fc['expansion'], reconfig=fc['reconfig'], opening=fc['open'],
                         n_open=int(sum(sum(D['y'][e]) for e in D['y'])),
                         n_new=int(sum(sum(D['y'][e][len(inst['sets'][e + 'E']):]) for e in D['y'])),
                         n_modules=int(sum((D['w'][e] >= 0).sum() for e in D['w'])),
                         n_reconf=int(sum(((D['z'][e] != np.array(inst['current_mode'][e])) & (D['y'][e] == 1)).sum() for e in D['z'])),
                         exp_unmet=float(p @ [k['unmet'] for k in K]), exp_uncoll=float(p @ [k['uncollected'] for k in K]),
                         exp_closed_loop=float(p @ [k['closed_loop'] for k in K]),
                         exp_xi=float(p @ [k['xi'] for k in K])))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(ROOT, 'results', 'sensitivity.csv'), index=False)
