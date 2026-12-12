"""Case study: solves every redesign strategy exactly (HiGHS), evaluates all designs under the
base fuzzy robust objective and out-of-sample.  Outputs results/case_*.csv|json."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src')); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from dfrclsc.instance import load
from dfrclsc.model import default_cfg, solve_exact, empty_design, DesignEvaluator, fixed_cost, build, kpis
from dfrclsc.evaluate import out_of_sample
from dfrclsc.data_io import ROOT
from configs import STRATEGIES

inst = load(os.path.join(ROOT, 'instances', 'ontario_2030.json'))
base = default_cfg()
ev = DesignEvaluator(inst, base)
designs, rows, kp = {}, [], []
def ser(D):
    return {k: {e: v.tolist() for e, v in D[k].items()} for k in D}
for code, label, over in STRATEGIES:
    t0 = time.time()
    if over is None:
        D = empty_design(inst); own = np.nan; gap = 0.0; status = 'given'; st = 0.0
    else:
        cfg = default_cfg(**over)
        r = solve_exact(inst, cfg, time_limit=900, gap=1e-4)
        D, own, gap, status, st = r['design'], r['obj'], r['gap'], r['status'], r['time']
    designs[code] = ser(D)
    fb = ev.evaluate(D, want_duals=True); x = fb['x']
    K = kpis(inst, ev.meta, x)
    fc = fixed_cost(inst, D)
    p = np.array([k['prob'] for k in K]); xi = np.array([k['xi'] for k in K])
    oos = out_of_sample(inst, D, n=500, seed=2026)
    tot = np.array([o['total'] for o in oos]); q95 = np.quantile(tot, 0.95)
    rows.append(dict(code=code, label=label, status=status, solve_time=st, own_obj=own, own_gap=gap,
                     robust_obj=fb['obj'], fixed=fc['total'], fc_open=fc['open'], fc_close=fc['close'], fc_fixed_op=fc['fixed_op'],
                     fc_expansion=fc['expansion'], fc_reconfig=fc['reconfig'],
                     exp_recourse=float(p @ xi), exp_total=float(fc['total'] + p @ xi),
                     upper_dev=float(p @ np.maximum(0, xi - p @ xi)),
                     exp_unmet=float(p @ np.array([k['unmet'] for k in K])),
                     exp_uncollected=float(p @ np.array([k['uncollected'] for k in K])),
                     exp_closed_loop=float(p @ np.array([k['closed_loop'] for k in K])),
                     n_open={e: int(sum(D['y'][e])) for e in D['y']}, n_new={e: int(sum(D['y'][e][len(inst['sets'][e+'E']):])) for e in D['y']},
                     n_closed={e: int(len(inst['sets'][e+'E']) - sum(D['y'][e][:len(inst['sets'][e+'E'])])) for e in D['y']},
                     n_modules=int(sum((D['w'][e] >= 0).sum() for e in D['w'])),
                     n_reconf=int(sum(((D['z'][e] != np.array(inst['current_mode'][e])) & (D['y'][e] == 1)).sum() for e in D['z'])),
                     oos_mean=float(tot.mean()), oos_std=float(tot.std()), oos_p95=float(q95), oos_cvar95=float(tot[tot >= q95].mean()),
                     oos_unmet=float(np.mean([o['unmet'] for o in oos])), oos_uncoll=float(np.mean([o['uncollected'] for o in oos])),
                     oos_p_short=float(np.mean([(o['unmet'] > 1e-6) or (o['uncollected'] > 1e-6) for o in oos]))))
    for k in K:
        k['code'] = code; kp.append(k)
    print(f'{code:8s} {status:8s} own={own:9.3f} robust={fb["obj"]:9.3f} oos={tot.mean():9.3f} t={time.time()-t0:6.1f}s', flush=True)
os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(ROOT, 'results', 'case_strategies.csv'), index=False)
pd.DataFrame(kp).to_csv(os.path.join(ROOT, 'results', 'case_kpis_by_scenario.csv'), index=False)
json.dump(designs, open(os.path.join(ROOT, 'results', 'case_designs.json'), 'w'), indent=1)
