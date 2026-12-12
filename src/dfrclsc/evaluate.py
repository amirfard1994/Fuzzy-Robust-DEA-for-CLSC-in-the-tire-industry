"""Evaluation utilities: fuzzy-scenario KPI tables for DEA and out-of-sample simulation."""
import numpy as np
from .model import build, default_cfg, kpis, fixed_cost, scenario_rhs
from .fuzzy import mul


def vertex_rhs(inst, scen_idx=None):
    """Pseudo-scenarios: every fuzzy scenario evaluated at its three TFN vertices."""
    scen = inst['scenarios'] if scen_idx is None else [inst['scenarios'][i] for i in scen_idx]
    D, R, rho, p, names = [], [], [], [], []
    for s in scen:
        for v in range(3):
            D.append([dk[v] for dk in s['D']]); R.append([s['alpha'][v] * dk[v] for dk in s['D']])
            rho.append(s['rho'][v]); p.append(s['prob'] / 3.0); names.append(f"{s['name']}|v{v+1}")
    return dict(p=np.array(p), D=np.array(D), R=np.array(R), rho=np.array(rho), names=names)


def fuzzy_kpi_table(inst, design, omega=1.0):
    """Returns per fuzzy scenario s the TFN (sorted vertex values) of the DEA inputs/outputs."""
    rhs = vertex_rhs(inst)
    cfg = default_cfg(lam=0.0, omega=omega, rhs=rhs)
    b, meta = build(inst, cfg, mip=False, design=design)
    h = b.to_highs(mip=False); h.run()
    x = np.array(h.getSolution().col_value)
    K = kpis(inst, meta, x)
    pu, pv = inst['cost']['pen_u'] * 1e-3, inst['cost']['pen_v'] * 1e-3
    for k in K:
        k['opcost'] = k['xi'] - omega * (pu * k['unmet'] + pv * k['uncollected'])
        k['short'] = k['unmet'] + k['uncollected']
        k['short_cost'] = pu * k['unmet'] + pv * k['uncollected']      # MCAD (penalty-weighted shortfall)
        k['recovered'] = k['closed_loop'] + k['secondary']
    nS = len(inst['scenarios'])
    out = []
    for s in range(nS):
        blk = K[3 * s:3 * s + 3]
        rec = dict(scenario=inst['scenarios'][s]['name'], prob=inst['scenarios'][s]['prob'])
        for key in ('opcost', 'tkm', 'served', 'collected', 'closed_loop', 'secondary', 'unmet', 'uncollected', 'short', 'short_cost', 'recovered'):
            vals = sorted(float(b_[key]) for b_ in blk)
            rec[key] = vals
        out.append(rec)
    return out, fixed_cost(inst, design)


def out_of_sample(inst, design, n=500, seed=123, omega=1.0):
    """Monte-Carlo evaluation of a fixed design: a fuzzy scenario is drawn with its probability and
    demand, return rate and recovery yield are drawn from triangular distributions on its TFNs."""
    rng = np.random.default_rng(seed)
    scen = inst['scenarios']; ps = np.array([s['prob'] for s in scen]); ps = ps / ps.sum()
    K = len(inst['sets']['K'])
    D, R, rho = [], [], []
    for _ in range(n):
        s = scen[rng.choice(len(scen), p=ps)]
        u = rng.random()
        def tri(t, u):
            a, m, b = t
            if b - a < 1e-12: return m
            F = (m - a) / (b - a)
            return a + np.sqrt(u * (b - a) * (m - a)) if u < F else b - np.sqrt((1 - u) * (b - a) * (b - m))
        dk = np.array([tri(d, u) for d in s['D']])          # common shock across markets
        al = tri(s['alpha'], rng.random()); rh = tri(s['rho'], rng.random())
        D.append(dk); R.append(al * dk); rho.append(rh)
    out = []
    B = 50
    fc = fixed_cost(inst, design)['total']
    for st in range(0, n, B):
        rhs = dict(p=np.ones(min(B, n - st)) / min(B, n - st), D=np.array(D[st:st + B]), R=np.array(R[st:st + B]),
                   rho=np.array(rho[st:st + B]), names=[f'mc{j}' for j in range(st, min(n, st + B))])
        cfg = default_cfg(lam=0.0, omega=omega, rhs=rhs)
        b, meta = build(inst, cfg, mip=False, design=design)
        h = b.to_highs(mip=False); h.run()
        x = np.array(h.getSolution().col_value)
        for k in kpis(inst, meta, x):
            k['total'] = fc + k['xi']; out.append(k)
    return out
