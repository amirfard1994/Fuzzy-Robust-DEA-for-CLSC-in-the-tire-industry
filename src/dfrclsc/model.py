"""Stage 3 - fuzzy robust CLSC network redesign model with capacity expansion and capacity
reconfiguration (mode switching).  Solved exactly with HiGHS (MILP) or, with the binary
design fixed, as a linear recourse programme used inside ALNS and for evaluation.

Units: flows in kilotonnes per year (kt); unit costs in CAD per tonne; fixed costs in million
CAD per year (MCAD).  The objective is reported in MCAD per year."""
import time
import numpy as np
import scipy.sparse as sp
import highspy
from .fuzzy import nec_geq, ev, mul

INF = highspy.kHighsInf
ECH = ('M', 'D', 'C', 'R')


def default_cfg(**kw):
    cfg = dict(lam=0.5, omega=1.0, eta=0.8, deviation='upper', allow_expansion=True, allow_reconfig=True,
               allow_closure=True, allow_opening=True, scenarios=None, rhs=None)
    cfg.update(kw)
    return cfg


def scenario_rhs(inst, cfg):
    """Crisp equivalents of the fuzzy scenario data.
    Demand and returns use the necessity-based crisp equivalent at level eta; the recovery
    yield uses the expected value of its TFN."""
    if cfg.get('rhs') is not None:
        return cfg['rhs']
    scen = [inst['scenarios'][i] for i in (cfg['scenarios'] or range(len(inst['scenarios'])))]
    p = np.array([s['prob'] for s in scen], float); p = p / p.sum()
    eta = cfg['eta']
    D = np.array([[nec_geq(dk, eta) for dk in s['D']] for s in scen])
    R = np.array([[nec_geq(mul(s['alpha'], dk), eta) for dk in s['D']] for s in scen])
    rho = np.array([ev(s['rho']) for s in scen])
    return dict(p=p, D=D, R=R, rho=rho, names=[s['name'] for s in scen])


class Builder:
    def __init__(self):
        self.c, self.lb, self.ub, self.integ = [], [], [], []
        self.rlb, self.rub = [], []
        self.ri, self.ci, self.v = [], [], []
        self.const = 0.0

    def var(self, cost=0.0, lb=0.0, ub=INF, integer=False):
        self.c.append(cost); self.lb.append(lb); self.ub.append(ub); self.integ.append(1 if integer else 0)
        return len(self.c) - 1

    def row(self, idx, val, lb=-INF, ub=INF):
        r = len(self.rlb); self.rlb.append(lb); self.rub.append(ub)
        self.ri.extend([r] * len(idx)); self.ci.extend(idx); self.v.extend(val)
        return r

    def to_highs(self, mip=True, quiet=True, threads=1):
        n, m = len(self.c), len(self.rlb)
        A = sp.csc_matrix((self.v, (self.ri, self.ci)), shape=(m, n))
        A.sum_duplicates()
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = n, m
        lp.col_cost_ = np.array(self.c, float)
        lp.col_lower_ = np.array(self.lb, float); lp.col_upper_ = np.array(self.ub, float)
        lp.row_lower_ = np.array(self.rlb, float); lp.row_upper_ = np.array(self.rub, float)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
        if mip:
            lp.integrality_ = [highspy.HighsVarType.kInteger if t else highspy.HighsVarType.kContinuous for t in self.integ]
        h = highspy.Highs()
        h.setOptionValue('output_flag', not quiet)
        h.setOptionValue('threads', threads)
        h.passModel(lp)
        return h


def build(inst, cfg, mip=True, design=None):
    """Builds the robust model.  If `design` is given the binary variables are fixed."""
    rhs = scenario_rhs(inst, cfg)
    p, Dq, Rq, rho = rhs['p'], rhs['D'], rhs['R'], rhs['rho']
    nS = len(p)
    S, K = inst['sets']['S'], inst['sets']['K']
    nE = {e: len(inst['sets'][e + 'E']) for e in ECH}
    nF = {e: len(inst['sets'][e + 'E']) + len(inst['sets'][e + 'N']) for e in ECH}
    G = inst['nG']
    cost, cap = inst['cost'], inst['cap']
    dist = {k: np.asarray(v, float) for k, v in inst['dist'].items()}
    arcsDK = inst['arcs']['DK']; arcsKC = inst['arcs']['KC']
    b = Builder()
    vm = dict(y={}, w={}, z={}, xS={}, xM={}, xD={}, xK={}, xC={}, xR={}, xO={}, P={}, u={}, v={}, xi={}, th={})
    rows = dict(capS={}, prod={}, rem={}, capD={}, capC={}, capR={}, dem={}, ret={}, rec={}, qual={}, link={})
    k_ = 1e-3   # CAD/t -> MCAD/kt
    # ---------------- first-stage variables
    for e in ECH:
        for i in range(nF[e]):
            existing = i < nE[e]
            if existing:
                fc = cost['fixed_op'][e][i]
                b.const += cost['close'][e][i]
                c_ = fc - cost['close'][e][i]          # close cost paid when y=0
                lb = 0.0 if cfg['allow_closure'] else 1.0
                ub = 1.0
            else:
                c_ = cost['fixed_op'][e][i] + cost['open'][e][i]
                lb = 0.0; ub = 1.0 if cfg['allow_opening'] else 0.0
            vm['y'][e, i] = b.var(c_, lb, ub, True)
        for i in range(nE[e]):
            for g in range(G):
                ub = 1.0 if cfg['allow_expansion'] else 0.0
                vm['w'][e, i, g] = b.var(inst['modules'][e][i][g]['cost'], 0.0, ub, True)
            b.row([vm['w'][e, i, g] for g in range(G)] + [vm['y'][e, i]], [1.0] * G + [-1.0], ub=0.0)
    for e in ('M', 'R'):
        modes = inst['modes'][e]
        for i in range(nF[e]):
            idx = []
            for q in range(len(modes)):
                allowed = inst['mode_allowed'][e][i][q]
                if not cfg['allow_reconfig'] and i < nE[e] and q != inst['current_mode'][e][i]:
                    allowed = False
                c_ = inst['mode_cost'][e][i][q]
                vm['z'][e, i, q] = b.var(c_, 0.0, 1.0 if allowed else 0.0, True)
                idx.append(vm['z'][e, i, q])
            b.row(idx + [vm['y'][e, i]], [1.0] * len(idx) + [-1.0], lb=0.0, ub=0.0)
    nfirst = len(b.c)
    # ---------------- second stage
    tc = cost['tc']
    nqM, nqR = len(inst['modes']['M']), len(inst['modes']['R'])
    for s in range(nS):
        ps = p[s]
        for a in range(len(S)):
            for m in range(nF['M']):
                vm['xS'][s, a, m] = b.var(0.0)
        for m in range(nF['M']):
            for d in range(nF['D']):
                vm['xM'][s, m, d] = b.var(0.0)
        for (d, k) in arcsDK:
            vm['xD'][s, d, k] = b.var(0.0)
        for (k, c) in arcsKC:
            vm['xK'][s, k, c] = b.var(0.0)
        for c in range(nF['C']):
            for r in range(nF['R']):
                vm['xC'][s, c, r] = b.var(0.0)
        for r in range(nF['R']):
            for m in range(nF['M']):
                vm['xR'][s, r, m] = b.var(0.0)
            vm['xO'][s, r] = b.var(0.0)
            for q in range(nqR):
                vm['P'][s, r, q] = b.var(0.0)
        for k in range(len(K)):
            vm['u'][s, k] = b.var(0.0)
            vm['v'][s, k] = b.var(0.0)
        vm['xi'][s] = b.var(ps, -INF, INF)
        thc = (2.0 if cfg['deviation'] == 'mad' else 1.0) * cfg['lam'] * ps
        vm['th'][s] = b.var(thc, 0.0, INF)
        # --- recourse cost xi_s = operational cost + omega * shortfall penalties (model robustness)
        idx, val = [vm['xi'][s]], [-1.0]
        for k in range(len(K)):
            idx += [vm['u'][s, k], vm['v'][s, k]]
            val += [cfg['omega'] * k_ * cost['pen_u'], cfg['omega'] * k_ * cost['pen_v']]
        for a in range(len(S)):
            for m in range(nF['M']):
                idx.append(vm['xS'][s, a, m]); val.append(k_ * (cost['pc_S'][a] + tc['raw'] * dist['SM'][a, m]))
        for m in range(nF['M']):
            for d in range(nF['D']):
                idx.append(vm['xM'][s, m, d]); val.append(k_ * (cost['vc_M'][m] + tc['fwd'] * dist['MD'][m, d]))
        for (d, k) in arcsDK:
            idx.append(vm['xD'][s, d, k]); val.append(k_ * (cost['vc_D'][d] + tc['fwd'] * dist['DK'][d, k]))
        for (k, c) in arcsKC:
            idx.append(vm['xK'][s, k, c]); val.append(k_ * (cost['vc_C'][c] + tc['rev'] * dist['KC'][k, c]))
        for c in range(nF['C']):
            for r in range(nF['R']):
                idx.append(vm['xC'][s, c, r]); val.append(k_ * tc['rev'] * dist['CR'][c, r])
        for r in range(nF['R']):
            for m in range(nF['M']):
                idx.append(vm['xR'][s, r, m]); val.append(k_ * (cost['vc_rem'][m] + tc['rec'] * dist['RM'][r, m]))
            idx.append(vm['xO'][s, r]); val.append(-k_ * cost['rev_O'])
            for q in range(nqR):
                idx.append(vm['P'][s, r, q]); val.append(k_ * (cost['vc_R'][r][q] + (1 - rho[s]) * cost['disp']))
        b.row(idx, val, lb=0.0, ub=0.0)
        # --- supplier capacity
        for a in range(len(S)):
            rows['capS'][s, a] = b.row([vm['xS'][s, a, m] for m in range(nF['M'])], [1.0] * nF['M'], ub=cap['S'][a])
        # --- manufacturers
        for m in range(nF['M']):
            iS = [vm['xS'][s, a, m] for a in range(len(S))]; iR = [vm['xR'][s, r, m] for r in range(nF['R'])]
            iD = [vm['xM'][s, m, d] for d in range(nF['D'])]
            b.row(iD + iS + iR, [1.0] * len(iD) + [-1.0] * (len(iS) + len(iR)), lb=0.0, ub=0.0)
            zi = [vm['z']['M', m, q] for q in range(nqM)]
            ex = m < nE['M']
            wi = [vm['w']['M', m, g] for g in range(G)] if ex else []
            rows['prod'][s, m] = b.row(iS + zi + wi, [1.0] * len(iS) + [-cap['M_prod'][m][q] for q in range(nqM)]
                                       + ([-inst['modules']['M'][m][g]['dprod'] for g in range(G)] if ex else []), ub=0.0)
            rows['rem'][s, m] = b.row(iR + zi + wi, [1.0] * len(iR) + [-cap['M_rem'][m][q] for q in range(nqM)]
                                      + ([-inst['modules']['M'][m][g]['drem'] for g in range(G)] if ex else []), ub=0.0)
        # --- distribution centres
        outDK = {d: [] for d in range(nF['D'])}; inK = {k: [] for k in range(len(K))}
        for (d, k) in arcsDK:
            outDK[d].append(vm['xD'][s, d, k]); inK[k].append(vm['xD'][s, d, k])
        for d in range(nF['D']):
            iM = [vm['xM'][s, m, d] for m in range(nF['M'])]
            b.row(iM + outDK[d], [1.0] * len(iM) + [-1.0] * len(outDK[d]), lb=0.0, ub=0.0)
            ex = d < nE['D']
            wi = [vm['w']['D', d, g] for g in range(G)] if ex else []
            rows['capD'][s, d] = b.row(outDK[d] + [vm['y']['D', d]] + wi,
                                       [1.0] * len(outDK[d]) + [-cap['D'][d]] + ([-inst['modules']['D'][d][g]['dcap'] for g in range(G)] if ex else []), ub=0.0)
        # --- markets
        outKC = {k: [] for k in range(len(K))}; inC = {c: [] for c in range(nF['C'])}
        for (k, c) in arcsKC:
            outKC[k].append(vm['xK'][s, k, c]); inC[c].append(vm['xK'][s, k, c])
        for k in range(len(K)):
            rows['dem'][s, k] = b.row(inK[k] + [vm['u'][s, k]], [1.0] * (len(inK[k]) + 1), lb=Dq[s, k], ub=Dq[s, k])
            rows['ret'][s, k] = b.row(outKC[k] + [vm['v'][s, k]], [1.0] * (len(outKC[k]) + 1), lb=Rq[s, k], ub=Rq[s, k])
        # --- collectors
        for c in range(nF['C']):
            oc = [vm['xC'][s, c, r] for r in range(nF['R'])]
            b.row(inC[c] + oc, [1.0] * len(inC[c]) + [-1.0] * len(oc), lb=0.0, ub=0.0)
            ex = c < nE['C']
            wi = [vm['w']['C', c, g] for g in range(G)] if ex else []
            rows['capC'][s, c] = b.row(inC[c] + [vm['y']['C', c]] + wi,
                                       [1.0] * len(inC[c]) + [-cap['C'][c]] + ([-inst['modules']['C'][c][g]['dcap'] for g in range(G)] if ex else []), ub=0.0)
        # --- recyclers
        for r in range(nF['R']):
            ic = [vm['xC'][s, c, r] for c in range(nF['C'])]; Pq = [vm['P'][s, r, q] for q in range(nqR)]
            b.row(ic + Pq, [1.0] * len(ic) + [-1.0] * nqR, lb=0.0, ub=0.0)
            ex = r < nE['R']
            zi = [vm['z']['R', r, q] for q in range(nqR)]
            wi = [vm['w']['R', r, g] for g in range(G)] if ex else []
            rows['capR'][s, r] = b.row(Pq + zi + wi, [1.0] * nqR + [-cap['R'][r][q] for q in range(nqR)]
                                       + ([-inst['modules']['R'][r][g]['dcap'] for g in range(G)] if ex else []), ub=0.0)
            bigM = max(cap['R'][r]) + (max(mm['dcap'] for mm in inst['modules']['R'][r]) if ex else 0.0)
            for q in range(nqR):
                rows['link'][s, r, q] = b.row([vm['P'][s, r, q], vm['z']['R', r, q]], [1.0, -bigM], ub=0.0)
            oR = [vm['xR'][s, r, m] for m in range(nF['M'])]
            rows['rec'][s, r] = b.row(oR + [vm['xO'][s, r]] + Pq, [1.0] * (len(oR) + 1) + [-rho[s]] * nqR, lb=0.0, ub=0.0)
            rows['qual'][s, r] = b.row(oR + Pq, [1.0] * len(oR) + [-rho[s] * inst['beta'][q] for q in range(nqR)], ub=0.0)
    # --- solution-robustness term (Mulvey et al., 1995)
    #     'upper': upper semi-deviation   theta_s >= xi_s - sum_s' p xi_s'
    #     'mad'  : mean absolute deviation via Yu & Li (2000): theta_s >= sum_s' p xi_s' - xi_s, cost 2*lam
    sign = -1.0 if cfg['deviation'] == 'upper' else 1.0
    for s in range(nS):
        b.row([vm['th'][s], vm['xi'][s]] + [vm['xi'][t] for t in range(nS)],
              [1.0, sign] + [-sign * p[t] for t in range(nS)], lb=0.0)
    if design is not None:
        lb_, ub_ = design_bounds(inst, vm, design)
        for j, (l, u) in zip(lb_.keys(), zip(lb_.values(), ub_.values())):
            b.lb[j] = l; b.ub[j] = u
    meta = dict(vm=vm, rows=rows, rhs=rhs, nfirst=nfirst, const=b.const, nE=nE, nF=nF, G=G)
    return b, meta


# ----------------------------------------------------------------- design handling
def empty_design(inst):
    nE = {e: len(inst['sets'][e + 'E']) for e in ECH}
    nF = {e: nE[e] + len(inst['sets'][e + 'N']) for e in ECH}
    return dict(y={e: np.array([1] * nE[e] + [0] * (nF[e] - nE[e])) for e in ECH},
                w={e: np.full(nE[e], -1) for e in ECH},
                z={e: np.array(inst['current_mode'][e]) for e in ('M', 'R')})


def copy_design(D):
    return dict(y={e: v.copy() for e, v in D['y'].items()}, w={e: v.copy() for e, v in D['w'].items()},
                z={e: v.copy() for e, v in D['z'].items()})


def design_key(D):
    return tuple(np.concatenate([np.concatenate([D['y'][e] for e in ECH]), np.concatenate([D['w'][e] for e in ECH]),
                                 np.concatenate([D['z'][e] for e in ('M', 'R')])]).tolist())


def design_bounds(inst, vm, D):
    lb, ub = {}, {}
    for (e, i), j in vm['y'].items():
        lb[j] = ub[j] = float(D['y'][e][i])
    for (e, i, g), j in vm['w'].items():
        val = 1.0 if (D['y'][e][i] == 1 and D['w'][e][i] == g) else 0.0
        lb[j] = ub[j] = val
    for (e, i, q), j in vm['z'].items():
        val = 1.0 if (D['y'][e][i] == 1 and D['z'][e][i] == q) else 0.0
        lb[j] = ub[j] = val
    return lb, ub


def design_from_solution(inst, meta, x):
    vm = meta['vm']; D = empty_design(inst)
    for (e, i), j in vm['y'].items():
        D['y'][e][i] = int(round(x[j]))
    for e in ECH:
        D['w'][e][:] = -1
    for (e, i, g), j in vm['w'].items():
        if x[j] > 0.5:
            D['w'][e][i] = g
    for (e, i, q), j in vm['z'].items():
        if x[j] > 0.5:
            D['z'][e][i] = q
    return D


def fixed_cost(inst, D, cfg=None):
    """First-stage annualised cost (MCAD/yr) of a design, by component."""
    out = dict(close=0.0, open=0.0, fixed_op=0.0, expansion=0.0, reconfig=0.0)
    for e in ECH:
        nE = len(inst['sets'][e + 'E'])
        for i, yv in enumerate(D['y'][e]):
            if i < nE:
                if yv == 0:
                    out['close'] += inst['cost']['close'][e][i]
                else:
                    out['fixed_op'] += inst['cost']['fixed_op'][e][i]
                    if D['w'][e][i] >= 0:
                        out['expansion'] += inst['modules'][e][i][D['w'][e][i]]['cost']
            elif yv == 1:
                out['open'] += inst['cost']['open'][e][i]; out['fixed_op'] += inst['cost']['fixed_op'][e][i]
    for e in ('M', 'R'):
        for i, yv in enumerate(D['y'][e]):
            if yv == 1:
                out['reconfig'] += inst['mode_cost'][e][i][D['z'][e][i]]
    out['total'] = sum(out.values())
    return out


# ----------------------------------------------------------------- exact solution
def solve_exact(inst, cfg, time_limit=600, gap=1e-4, quiet=True, threads=1):
    t0 = time.time()
    b, meta = build(inst, cfg, mip=True)
    h = b.to_highs(mip=True, quiet=quiet, threads=threads)
    h.setOptionValue('time_limit', float(time_limit)); h.setOptionValue('mip_rel_gap', gap)
    tb = time.time() - t0
    h.run()
    info = h.getInfo(); st = h.getModelStatus()
    res = dict(status=h.modelStatusToString(st), build_time=tb, time=time.time() - t0)
    if info.primal_solution_status >= 1 or st == highspy.HighsModelStatus.kOptimal:
        x = np.array(h.getSolution().col_value)
        res.update(obj=info.objective_function_value + meta['const'], bound=info.mip_dual_bound + meta['const'],
                   gap=info.mip_gap, design=design_from_solution(inst, meta, x), x=x, nodes=info.mip_node_count)
    else:
        res.update(obj=np.nan, bound=np.nan, gap=np.nan, design=None)
    res['meta'] = meta
    return res


def solve_lp_relaxation(inst, cfg):
    b, meta = build(inst, cfg, mip=False)
    h = b.to_highs(mip=False)
    h.run()
    x = np.array(h.getSolution().col_value)
    return h.getInfo().objective_function_value + meta['const'], x, meta


class DesignEvaluator:
    """Evaluates fixed designs by solving the linear recourse programme with warm starts."""
    def __init__(self, inst, cfg):
        self.inst, self.cfg = inst, cfg
        b, meta = build(inst, cfg, mip=False, design=empty_design(inst))
        self.meta = meta
        self.h = b.to_highs(mip=False)
        self.h.setOptionValue('presolve', 'off')
        self.fcols = np.array(sorted(list(meta['vm']['y'].values()) + list(meta['vm']['w'].values()) + list(meta['vm']['z'].values())), dtype=np.int32)
        self.cache = {}
        self.n_eval = 0; self.t_eval = 0.0

    def evaluate(self, D, want_duals=False):
        key = design_key(D)
        if key in self.cache and not want_duals:
            return self.cache[key]
        t0 = time.time()
        lb, ub = design_bounds(self.inst, self.meta['vm'], D)
        cols = np.array(list(lb.keys()), dtype=np.int32)
        self.h.changeColsBounds(len(cols), cols, np.array([lb[j] for j in cols]), np.array([ub[j] for j in cols]))
        self.h.run()
        info = self.h.getInfo()
        obj = info.objective_function_value + self.meta['const']
        out = dict(obj=obj)
        if want_duals:
            sol = self.h.getSolution()
            out['x'] = np.array(sol.col_value); out['dual'] = np.array(sol.row_dual)
        self.cache[key] = dict(obj=obj)
        self.n_eval += 1; self.t_eval += time.time() - t0
        return out

    def solution(self):
        sol = self.h.getSolution()
        return np.array(sol.col_value), np.array(sol.row_dual)


def kpis(inst, meta, x, cfg=None):
    """Scenario-wise key performance indicators extracted from a solution vector."""
    vm, rhs = meta['vm'], meta['rhs']
    nS = len(rhs['p'])
    distm = {k: np.asarray(v, float) for k, v in inst['dist'].items()}
    out = []
    for s in range(nS):
        g = lambda key: sum(x[j] for kk, j in vm[key].items() if kk[0] == s)
        served = sum(x[j] for kk, j in vm['xD'].items() if kk[0] == s)
        tkm = (sum(x[j] * distm['SM'][kk[1], kk[2]] for kk, j in vm['xS'].items() if kk[0] == s)
               + sum(x[j] * distm['MD'][kk[1], kk[2]] for kk, j in vm['xM'].items() if kk[0] == s)
               + sum(x[j] * distm['DK'][kk[1], kk[2]] for kk, j in vm['xD'].items() if kk[0] == s)
               + sum(x[j] * distm['KC'][kk[1], kk[2]] for kk, j in vm['xK'].items() if kk[0] == s)
               + sum(x[j] * distm['CR'][kk[1], kk[2]] for kk, j in vm['xC'].items() if kk[0] == s)
               + sum(x[j] * distm['RM'][kk[1], kk[2]] for kk, j in vm['xR'].items() if kk[0] == s))
        out.append(dict(scenario=rhs['names'][s], prob=float(rhs['p'][s]), demand=float(rhs['D'][s].sum()),
                        served=float(served), unmet=float(g('u')), returns=float(rhs['R'][s].sum()),
                        collected=float(sum(x[j] for kk, j in vm['xK'].items() if kk[0] == s)), uncollected=float(g('v')),
                        closed_loop=float(g('xR')), secondary=float(g('xO')), virgin=float(g('xS')),
                        processed=float(g('P')), tkm=float(tkm), xi=float(x[vm['xi'][s]])))
    return out
