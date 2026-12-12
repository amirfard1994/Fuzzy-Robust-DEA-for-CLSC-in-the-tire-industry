"""ALNS parameter tuning (full factorial on the destruction rate phi and the initial
temperature fraction T0) on two tuning instances that are not used in the benchmark report."""
import sys, os, time, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from dfrclsc.instance import load
from dfrclsc.model import default_cfg
from dfrclsc.alns import ALNS
from dfrclsc.data_io import ROOT

PHI = (0.1, 0.2, 0.3); T0 = (0.005, 0.01, 0.02); SEEDS = (11, 12); BUDGET = 45
rows = []
for name in ('B3_s2', 'B6_s2'):
    inst = load(os.path.join(ROOT, 'instances', f'{name}.json'))
    for phi, t0, sd in itertools.product(PHI, T0, SEEDS):
        a = ALNS(inst, default_cfg(), seed=sd, phi=phi, T0_frac=t0, max_iter=10 ** 6, time_limit=BUDGET)
        r = a.run()
        rows.append(dict(instance=name, phi=phi, T0_frac=t0, seed=sd, obj=r['obj'], iters=r['iters']))
        print(name, phi, t0, sd, round(r['obj'], 3), r['iters'], flush=True)
df = pd.DataFrame(rows)
df['best'] = df.groupby('instance')['obj'].transform('min')
df['RPD'] = 100 * (df['obj'] - df['best']) / df['best']
df.to_csv(os.path.join(ROOT, 'results', 'alns_tuning.csv'), index=False)
print(df.groupby(['phi', 'T0_frac'])['RPD'].mean().round(4))
