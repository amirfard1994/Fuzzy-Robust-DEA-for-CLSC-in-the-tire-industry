"""Instance construction: (i) the Ontario tire CLSC case calibrated on public data and
(ii) a synthetic generator for the scalability benchmark.  All instances are JSON-serialisable."""
import json, os
import numpy as np
from .data_io import load_nodes, ROOT

CIRCUITY = 1.25        # road-to-great-circle distance factor (assumed; see paper, Section 5)
CRF = 0.0937           # capital recovery factor: 8 % over 25 years
NG = 3                 # expansion modules (+20 %, +35 %, +50 % of base capacity)
MOD_FRAC = (0.20, 0.35, 0.50)
MOD_SCALE = (1.00, 0.95, 0.90)   # economies of scale on module capex per unit


def haversine(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def dmat(A, B, coords, planar=False):
    M = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            if planar:
                M[i, j] = CIRCUITY * float(np.hypot(coords[a][0] - coords[b][0], coords[a][1] - coords[b][1]))
            else:
                M[i, j] = CIRCUITY * haversine(coords[a], coords[b])
    return M


# unit economic parameters (CAD) - see Table "case parameters" in the paper
ECON = dict(
    capex_per_kt=dict(M=6.0, D=1.2, C=0.6, R=2.5),        # MCAD per kt/yr of capacity
    fixed_op_per_kt=dict(M=0.25, D=0.06, C=0.04, R=0.10), # MCAD per kt/yr per year
    close_frac=0.35,                                       # closing cost as a share of annualised capex
    vc_M=850.0, vc_rem=650.0, vc_D=45.0, vc_C=55.0, vc_R=(110.0, 185.0), disp=95.0, rev_O=60.0,
    tc=dict(raw=0.12, fwd=0.16, rev=0.22, rec=0.14),       # CAD per tonne-km
    pen_u=12000.0, pen_v=1500.0,                          # CAD per tonne
    mode_M=dict(names=['production-oriented', 'balanced', 'remanufacturing-oriented'],
                prod=(1.00, 0.92, 0.82), rem=(0.04, 0.12, 0.24), switch=(0.0, 0.6, 1.5), install=(0.0, 0.4, 1.0)),
    mode_R=dict(names=['shredding (TDA/TDF)', 'crumb-rubber (material)'], cap=(1.00, 0.80), beta=(0.05, 0.30),
                switch=(0.0, 0.8), install=(0.0, 0.5)))


def _facility_block(e, caps_E, caps_N, econ=ECON):
    cpk, fpk = econ['capex_per_kt'][e], econ['fixed_op_per_kt'][e]
    caps = list(caps_E) + list(caps_N)
    fixed_op = [fpk * k for k in caps]
    openc = [0.0] * len(caps_E) + [CRF * cpk * k for k in caps_N]
    close = [econ['close_frac'] * CRF * cpk * k for k in caps_E] + [0.0] * len(caps_N)
    mods = [[dict(frac=MOD_FRAC[g], dcap=MOD_FRAC[g] * k, cost=CRF * cpk * MOD_FRAC[g] * k * MOD_SCALE[g]) for g in range(NG)] for k in caps_E]
    return caps, fixed_op, openc, close, mods


def assemble(name, sets, coords, Kcap, demand_base, growth_tfn, alpha_levels, rho_tfn, pc_S, capS,
             planar=False, mode_allowed_M=None, knear=None, econ=ECON):
    """Kcap: dict e -> (caps existing, caps candidates) in kt/yr (base capacity in mode 0)."""
    S, K = sets['S'], sets['K']
    M = sets['ME'] + sets['MN']; D = sets['DE'] + sets['DN']; C = sets['CE'] + sets['CN']; R = sets['RE'] + sets['RN']
    dist = dict(SM=dmat(S, M, coords, planar), MD=dmat(M, D, coords, planar), DK=dmat(D, K, coords, planar),
                KC=dmat(K, C, coords, planar), CR=dmat(C, R, coords, planar), RM=dmat(R, M, coords, planar))
    if knear is None:
        arcsDK = [(d, k) for d in range(len(D)) for k in range(len(K))]
        arcsKC = [(k, c) for k in range(len(K)) for c in range(len(C))]
    else:
        arcsDK = sorted({(int(d), k) for k in range(len(K)) for d in np.argsort(dist['DK'][:, k])[:min(knear, len(D))]})
        arcsKC = sorted({(k, int(c)) for k in range(len(K)) for c in np.argsort(dist['KC'][k, :])[:min(knear, len(C))]})
    cap, cost, modules = {}, dict(fixed_op={}, open={}, close={}), {}
    for e in ('M', 'D', 'C', 'R'):
        caps, fo, op, cl, mods = _facility_block(e, *Kcap[e], econ=econ)
        cost['fixed_op'][e], cost['open'][e], cost['close'][e], modules[e] = fo, op, cl, mods
        cap[e] = caps
    mM, mR = econ['mode_M'], econ['mode_R']
    nME, nRE = len(sets['ME']), len(sets['RE'])
    cap['M_prod'] = [[k * f for f in mM['prod']] for k in cap['M']]
    cap['M_rem'] = [[k * f for f in mM['rem']] for k in cap['M']]
    for m in range(nME):     # modules expand production and remanufacturing proportionally to mode-0 shares
        for g in range(NG):
            modules['M'][m][g]['dprod'] = modules['M'][m][g]['dcap'] * mM['prod'][0]
            modules['M'][m][g]['drem'] = modules['M'][m][g]['dcap'] * mM['rem'][0]
    cap['R'] = [[k * f for f in mR['cap']] for k in cap['R']]
    cap['S'] = list(capS)
    mode_cost = dict(M=[[(mM['switch'][q] if i < nME else mM['install'][q]) * (cap['M'][i] / 40.0) for q in range(3)] for i in range(len(M))],
                     R=[[(mR['switch'][q] if i < nRE else mR['install'][q]) * (cap['R'][i][0] / 30.0) for q in range(2)] for i in range(len(R))])
    if mode_allowed_M is None:
        mode_allowed_M = [[True] * 3 for _ in M]
    mode_allowed = dict(M=mode_allowed_M, R=[[True, True] for _ in R])
    cost.update(pc_S=list(pc_S), vc_M=[econ['vc_M']] * len(M), vc_rem=[econ['vc_rem']] * len(M),
                vc_D=[econ['vc_D']] * len(D), vc_C=[econ['vc_C']] * len(C), vc_R=[list(econ['vc_R']) for _ in R],
                disp=econ['disp'], rev_O=econ['rev_O'], tc=econ['tc'], pen_u=econ['pen_u'], pen_v=econ['pen_v'])
    # ---------------- fuzzy scenarios (3 demand levels x 3 return levels)
    gL, gM, gU = growth_tfn
    dlev = dict(L=(gL, 0.5 * (gL + gM), gM), M=(0.5 * (gL + gM), gM, 0.5 * (gM + gU)), H=(gM, 0.5 * (gM + gU), gU))
    probs = dict(L=0.25, M=0.5, H=0.25)
    scen = []
    for dl in ('L', 'M', 'H'):
        for rl in ('L', 'M', 'H'):
            Dk = [[float(demand_base[k] * f) for f in dlev[dl]] for k in range(len(K))]
            scen.append(dict(name=f'D{dl}-R{rl}', prob=probs[dl] * probs[rl], D=Dk, alpha=list(alpha_levels[rl]), rho=list(rho_tfn)))
    inst = dict(name=name, sets=sets, coords={k: list(map(float, v)) for k, v in coords.items()}, planar=planar,
                dist={k: v.round(2).tolist() for k, v in dist.items()}, arcs=dict(DK=arcsDK, KC=arcsKC),
                nG=NG, cap=cap, cost=cost, modules=modules,
                modes=dict(M=mM['names'], R=mR['names']), beta=list(mR['beta']),
                current_mode=dict(M=[0] * len(M), R=[0] * len(R)), mode_allowed=mode_allowed, mode_cost=mode_cost,
                scenarios=scen, demand_base=list(map(float, demand_base)), growth_tfn=list(growth_tfn))
    return inst


def alpha_levels_from_data():
    """Return-rate (collection-rate) levels anchored on Ontario observations:
    low = 2024 collection rate (0.735), mid = 2016 OTS collection ratio (142,603/179,903 = 0.793),
    high = 0.85 collection requirement in force until 2024.  Fuzzy partition between levels."""
    lo, mi, hi = 0.7349, 142603 / 179903, 0.85
    return dict(L=(lo - (mi - lo), lo, mi), M=(lo, mi, hi), H=(mi, hi, hi + (hi - mi)))


def rho_from_data():
    """Recovery yield TFN: 2016 recycled/processed (109,471/136,748), mean 2021-22 recovery rate,
    2024 recovery rate."""
    return (109471 / 136748, 0.5 * (0.8663 + 0.8714), 0.9011)


def build_case():
    nodes = load_nodes().set_index('name')
    coords = {n: (r.lat, r.lon) for n, r in nodes.iterrows()}
    K = [n for n, r in nodes.iterrows() if r.province == 'ON' and not np.isnan(r.population_2021)]
    pop = nodes.loc[K, 'population_2021'].astype(float).values
    growth = json.load(open(os.path.join(ROOT, 'data', 'processed', 'demand_growth_tfn.json')))
    base_supply_kt = 130514 / 0.65 / 1000.0          # 2025 basis implied by RPRA recovery requirement (kt)
    demand_base = base_supply_kt * pop / pop.sum()
    sets = dict(S=['Sarnia', 'Hamilton', 'Montreal', 'Detroit-Windsor gateway'],
                ME=['Napanee', 'Joliette', 'Buffalo-Niagara gateway'], MN=['Woodstock', 'London', 'Cornwall'],
                DE=['Mississauga', 'Ottawa', 'London', 'Greater Sudbury'],
                DN=['Barrie', 'Kingston', 'Windsor', 'Kitchener-Waterloo', 'Thunder Bay'],
                K=K,
                CE=['Toronto', 'Hamilton', 'Ottawa', 'London', 'Greater Sudbury'],
                CN=['Windsor', 'Kingston', 'Barrie', 'Kitchener-Waterloo', 'Peterborough', 'Thunder Bay', 'North Bay', 'Oshawa'],
                RE=['Brantford', 'Ottawa', 'Sarnia'], RN=['Kingston', 'Barrie', 'Greater Sudbury', 'Woodstock', 'Oshawa'])
    Kcap = dict(M=([45.0, 50.0, 110.0], [40.0, 40.0, 30.0]),
                D=([90.0, 30.0, 30.0, 15.0], [30.0, 25.0, 25.0, 35.0, 10.0]),
                C=([55.0, 20.0, 18.0, 15.0, 8.0], [15.0, 12.0, 15.0, 18.0, 10.0, 6.0, 6.0, 18.0]),
                R=([55.0, 25.0, 30.0], [35.0, 35.0, 20.0, 40.0, 35.0]))
    pc_S = [1850.0, 1950.0, 1900.0, 1880.0]
    capS = [120.0, 80.0, 90.0, 120.0]
    # the U.S. gateway aggregates imports and cannot be reconfigured towards remanufacturing
    mode_allowed_M = [[True] * 3, [True] * 3, [True, False, False], [True] * 3, [True] * 3, [True] * 3]
    inst = assemble('Ontario-2030', sets, coords, Kcap, demand_base,
                    (growth['G_low'], growth['G_mode'], growth['G_high']),
                    alpha_levels_from_data(), rho_from_data(), pc_S, capS, mode_allowed_M=mode_allowed_M)
    inst['cap']['M_rem'][2] = [0.0, 0.0, 0.0]
    for g in range(NG):
        inst['modules']['M'][2][g]['drem'] = 0.0
    inst['base_supply_kt'] = base_supply_kt
    return inst


SIZES = {  # |S|, ME, MN, DE, DN, |K|, CE, CN, RE, RN
    'B1': (2, 2, 2, 2, 3, 10, 2, 3, 2, 2), 'B2': (3, 2, 3, 3, 4, 20, 3, 4, 2, 3),
    'B3': (3, 3, 3, 4, 6, 30, 4, 6, 3, 4), 'B4': (4, 3, 4, 5, 8, 40, 5, 8, 3, 5),
    'B5': (4, 4, 5, 6, 10, 60, 6, 10, 4, 6), 'B6': (5, 4, 6, 8, 12, 80, 8, 12, 4, 8),
    'B7': (6, 5, 8, 10, 15, 100, 10, 15, 5, 10), 'B8': (6, 6, 10, 12, 20, 150, 12, 20, 6, 12),
    'B9': (8, 8, 12, 14, 25, 200, 14, 25, 8, 15), 'B10': (10, 10, 15, 16, 30, 250, 16, 30, 10, 18)}


def generate_synthetic(size, seed):
    rng = np.random.default_rng(seed)
    nS, nME, nMN, nDE, nDN, nK, nCE, nCN, nRE, nRN = SIZES[size]
    sets = dict(S=[f'S{i}' for i in range(nS)], ME=[f'ME{i}' for i in range(nME)], MN=[f'MN{i}' for i in range(nMN)],
                DE=[f'DE{i}' for i in range(nDE)], DN=[f'DN{i}' for i in range(nDN)], K=[f'K{i}' for i in range(nK)],
                CE=[f'CE{i}' for i in range(nCE)], CN=[f'CN{i}' for i in range(nCN)], RE=[f'RE{i}' for i in range(nRE)],
                RN=[f'RN{i}' for i in range(nRN)])
    coords = {n: tuple(rng.uniform(0, 600, 2)) for grp in sets.values() for n in grp}
    demand_base = rng.uniform(2.0, 12.0, nK)
    tot = demand_base.sum()
    growth = (0.85, 1.10, 1.45)
    need = tot * growth[1]; ret = need * 0.8
    def split(total, n, lo=0.6, hi=1.4):
        w = rng.uniform(lo, hi, n); return (total * w / w.sum()).round(2).tolist()
    Kcap = dict(M=(split(0.80 * need, nME), split(0.80 * need, nMN)),
                D=(split(0.75 * need, nDE), split(0.90 * need, nDN)),
                C=(split(0.60 * ret, nCE), split(0.90 * ret, nCN)),
                R=(split(0.60 * ret, nRE), split(0.90 * ret, nRN)))
    pc_S = rng.uniform(1800, 1980, nS).round(1).tolist()
    capS = split(1.6 * need, nS)
    inst = assemble(f'{size}-{seed}', sets, coords, Kcap, demand_base, growth, alpha_levels_from_data(),
                    rho_from_data(), pc_S, capS, planar=True, knear=8)
    return inst


def save(inst, path):
    json.dump(inst, open(path, 'w'))


def load(path):
    inst = json.load(open(path))
    inst['arcs'] = {k: [tuple(a) for a in v] for k, v in inst['arcs'].items()}
    return inst
