"""Exact (HiGHS) versus ALNS on the case and the synthetic instances.
usage: python 05_benchmark.py exact|alns"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from dfrclsc.instance import load, SIZES
from dfrclsc.model import default_cfg, solve_exact, build
from dfrclsc.alns import ALNS
from dfrclsc.data_io import ROOT

INSTANCES = ['ontario_2030'] + [f'{s}_s1' for s in SIZES]
if len(sys.argv) > 2:                       # optional subset, e.g. python 05_benchmark.py alns B9_s1 B10_s1
    INSTANCES = sys.argv[2:]
TL_EXACT = 600
BUDGET = {n: (240 if n.split('_')[0] in ('B5', 'B6', 'B7', 'B8', 'B9', 'B10') else 60) for n in INSTANCES}
SEEDS = (1, 2, 3)
mode = sys.argv[1]
out = os.path.join(ROOT, 'results', f'bench_{mode}.csv' if len(sys.argv) <= 2 else f'bench_{mode}_extra.csv')
rows = []
for name in INSTANCES:
    inst = load(os.path.join(ROOT, 'instances', f'{name}.json'))
    cfg = default_cfg()
    if mode == 'exact_budget':     # HiGHS with the same time budget as one ALNS run
        r = solve_exact(inst, cfg, time_limit=BUDGET[name], gap=1e-4)
        rows.append(dict(instance=name, status=r['status'], obj=r['obj'], bound=r['bound'], gap=r['gap'], time=r['time']))
        print(rows[-1], flush=True)
    elif mode == 'exact':
        b, _ = build(inst, cfg)
        r = solve_exact(inst, cfg, time_limit=TL_EXACT, gap=1e-4)
        rows.append(dict(instance=name, n_var=len(b.c), n_row=len(b.rlb), n_bin=int(sum(b.integ)),
                         status=r['status'], obj=r['obj'], bound=r['bound'], gap=r['gap'], time=r['time']))
        print(rows[-1], flush=True)
    else:
        for sd in SEEDS:
            a = ALNS(inst, cfg, seed=sd, max_iter=10 ** 6, time_limit=BUDGET[name])
            r = a.run()
            h = np.array(a.history)
            tb = float(h[np.argmax(h[:, 2] <= r['obj'] + 1e-9), 1])
            rows.append(dict(instance=name, seed=sd, obj=r['obj'], init_obj=r['init_obj'], time=r['time'],
                             time_to_best=tb, iters=r['iters'], n_eval=r['n_eval'],
                             stats=json.dumps({f'{k[0]}:{k[1]}': v for k, v in a.stats.items()})))
            hist = pd.DataFrame(h, columns=['iter', 'time', 'best', 'current'])
            hist.to_csv(os.path.join(ROOT, 'results', 'alns_hist', f'{name}_seed{sd}.csv'), index=False)
            print({k: v for k, v in rows[-1].items() if k != 'stats'}, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
