"""Stage 4 - adaptive large neighbourhood search (ALNS) for the fuzzy robust redesign model.
The search space is the first-stage design (facility status, expansion module, operating mode);
every candidate design is evaluated exactly by the linear recourse programme (warm-started HiGHS).
Destroy: random, low-utilisation, high fixed-cost-per-throughput, echelon shake.
Repair : random, dual-guided greedy (shadow prices of capacity rows), proximity, capacity-per-cost."""
import time, math
import numpy as np
from .model import (DesignEvaluator, empty_design, copy_design, solve_lp_relaxation, design_key, ECH, fixed_cost)

DESTROY = ['random', 'low-utilisation', 'cost-per-throughput', 'echelon-shake']
REPAIR = ['random', 'dual-greedy', 'proximity', 'capacity-per-cost']


class ALNS:
    def __init__(self, inst, cfg, seed=0, max_iter=300, time_limit=600, phi=0.1, T0_frac=0.01, T_end_ratio=1e-3,
                 segment=20, reaction=0.2, scores=(33.0, 9.0, 13.0), init='lp', ls_trigger=0.03, ls_moves=60, ls_moves_init=250,
                 verbose=False):
        self.ls_trigger, self.ls_moves, self.ls_moves_init = ls_trigger, ls_moves, ls_moves_init
        self.inst, self.cfg = inst, cfg
        self.rng = np.random.default_rng(seed)
        self.max_iter, self.time_limit, self.phi = max_iter, time_limit, phi
        self.T0_frac, self.T_end_ratio = T0_frac, T_end_ratio
        self.segment, self.reaction, self.scores = segment, reaction, scores
        self.init, self.verbose = init, verbose
        self.ev = DesignEvaluator(inst, cfg)
        m = self.ev.meta
        self.nE, self.nF, self.G = m['nE'], m['nF'], m['G']
        self.nS = len(m['rhs']['p'])
        self._index_columns()

    # ------------------------------------------------------------------ helpers
    def _index_columns(self):
        vm, rows = self.ev.meta['vm'], self.ev.meta['rows']
        thr = {}
        for (s, a, mm), j in vm['xS'].items(): thr.setdefault(('M', mm), []).append(j)
        for (s, r, mm), j in vm['xR'].items(): thr.setdefault(('M', mm), []).append(j)
        for (s, d, k), j in vm['xD'].items(): thr.setdefault(('D', d), []).append(j)
        for (s, k, c), j in vm['xK'].items(): thr.setdefault(('C', c), []).append(j)
        for (s, r, q), j in vm['P'].items(): thr.setdefault(('R', r), []).append(j)
        self.thr = {k: np.array(v) for k, v in thr.items()}
        caprows = {}
        for (s, mm), r in rows['prod'].items(): caprows.setdefault(('M', mm), []).append(r)
        for (s, mm), r in rows['rem'].items(): caprows.setdefault(('M', mm), []).append(r)
        for (s, d), r in rows['capD'].items(): caprows.setdefault(('D', d), []).append(r)
        for (s, c), r in rows['capC'].items(): caprows.setdefault(('C', c), []).append(r)
        for (s, r_), r in rows['capR'].items(): caprows.setdefault(('R', r_), []).append(r)
        self.caprows = {k: np.array(v) for k, v in caprows.items()}
        self.ucols = [np.array([j for (s_, k), j in vm['u'].items() if s_ == s]) for s in range(self.nS)]
        self.vcols = [np.array([j for (s_, k), j in vm['v'].items() if s_ == s]) for s in range(self.nS)]
        self.need_fwd = np.full(self.nS, 1e9); self.need_rev = np.full(self.nS, 1e9)
        self.scen_of_row = {}
        for key in ('prod', 'rem', 'capD', 'capC', 'capR'):
            for kk, r in rows[key].items():
                self.scen_of_row[r] = kk[0]
        self.remrows = {('M', mm): np.array([r for (s, m2), r in rows['rem'].items() if m2 == mm]) for mm in range(self.nF['M'])}
        self.prodrows = {('M', mm): np.array([r for (s, m2), r in rows['prod'].items() if m2 == mm]) for mm in range(self.nF['M'])}
        self.qualrows = {('R', r_): np.array([r for (s, r2), r in rows['qual'].items() if r2 == r_]) for r_ in range(self.nF['R'])}
        inst = self.inst
        self.basecap = {}
        for e in ECH:
            for i in range(self.nF[e]):
                c = inst['cap'][e][i]
                self.basecap[e, i] = float(c[0] if isinstance(c, list) else c)
        # proximity score: mean distance to the adjacent echelons (smaller is better)
        dist = {k: np.asarray(v, float) for k, v in inst['dist'].items()}
        dem = np.array(inst['demand_base'])
        self.prox = {}
        for i in range(self.nF['M']): self.prox['M', i] = float(dist['MD'][i].mean() + dist['SM'][:, i].mean())
        for i in range(self.nF['D']): self.prox['D', i] = float(dist['DK'][i] @ dem / dem.sum())
        for i in range(self.nF['C']): self.prox['C', i] = float(dist['KC'][:, i] @ dem / dem.sum())
        for i in range(self.nF['R']): self.prox['R', i] = float(dist['CR'][:, i].mean() + dist['RM'][i].mean())

    def fixed_item_cost(self, e, i):
        inst = self.inst
        if i < self.nE[e]:
            return inst['cost']['fixed_op'][e][i] - inst['cost']['close'][e][i]
        return inst['cost']['fixed_op'][e][i] + inst['cost']['open'][e][i]

    def evaluate(self, D, duals=False):
        r = self.ev.evaluate(D, want_duals=duals)
        return r

    def throughput(self, x):
        return {k: float(x[v].sum()) / self.nS for k, v in self.thr.items()}

    # ------------------------------------------------------------------ elements
    def active_elements(self, D):
        el = []
        for e in ECH:
            for i in range(self.nF[e]):
                if D['y'][e][i] == 1:
                    el.append(('y', e, i))
                    if i < self.nE[e] and D['w'][e][i] >= 0: el.append(('w', e, i))
                    if e in ('M', 'R') and D['z'][e][i] != self.inst['current_mode'][e][i]: el.append(('z', e, i))
        return el

    def inactive_elements(self, D):
        el = []
        for e in ECH:
            for i in range(self.nF[e]):
                if D['y'][e][i] == 0:
                    el.append(('y', e, i))
                else:
                    if i < self.nE[e] and D['w'][e][i] < self.G - 1: el.append(('w', e, i))
                    if e in ('M', 'R'):
                        allowed = [q for q, a in enumerate(self.inst['mode_allowed'][e][i]) if a and q != D['z'][e][i]]
                        if allowed and self.cfg.get('allow_reconfig', True) or (allowed and i >= self.nE[e]): el.append(('z', e, i))
        if not self.cfg.get('allow_expansion', True):
            el = [x for x in el if x[0] != 'w']
        if not self.cfg.get('allow_opening', True):
            el = [x for x in el if not (x[0] == 'y' and x[2] >= self.nE[x[1]])]
        return el

    def remove(self, D, el):
        t, e, i = el
        if t == 'y':
            if i < self.nE[e] and not self.cfg.get('allow_closure', True):
                return
            D['y'][e][i] = 0
            if i < self.nE[e]: D['w'][e][i] = -1
            if e in ('M', 'R'): D['z'][e][i] = self.inst['current_mode'][e][i]
        elif t == 'w':
            D['w'][e][i] = -1
        else:
            D['z'][e][i] = self.inst['current_mode'][e][i]

    def insert(self, D, el, choice=None):
        t, e, i = el
        if t == 'y':
            D['y'][e][i] = 1
            if e in ('M', 'R'):
                allowed = [q for q, a in enumerate(self.inst['mode_allowed'][e][i]) if a]
                D['z'][e][i] = choice if choice is not None else self.inst['current_mode'][e][i]
                if D['z'][e][i] not in allowed: D['z'][e][i] = allowed[0]
        elif t == 'w':
            D['w'][e][i] = choice if choice is not None else int(self.rng.integers(D['w'][e][i] + 1, self.G))
        else:
            allowed = [q for q, a in enumerate(self.inst['mode_allowed'][e][i]) if a and q != D['z'][e][i]]
            if allowed:
                D['z'][e][i] = choice if choice in allowed else int(self.rng.choice(allowed))

    # ------------------------------------------------------------------ destroy operators
    def n_remove(self, D):
        return max(1, int(round(self.phi * len(self.active_elements(D)) * self.rng.uniform(0.5, 1.0))))

    def destroy(self, op, D, state):
        D = copy_design(D)
        act = self.active_elements(D)
        n = self.n_remove(D)
        if op == 'random':
            pick = [act[j] for j in self.rng.choice(len(act), size=min(n, len(act)), replace=False)]
        elif op == 'low-utilisation':
            thr = state['thr']
            fac = [a for a in act if a[0] == 'y']
            util = [thr.get((e, i), 0.0) / max(self.basecap[e, i], 1e-9) for (_, e, i) in fac]
            order = np.argsort(np.array(util) + 1e-6 * self.rng.random(len(util)))
            pick = [fac[j] for j in order[:n]]
        elif op == 'cost-per-throughput':
            thr = state['thr']
            sc = []
            for (t, e, i) in act:
                if t == 'y': c = self.fixed_item_cost(e, i)
                elif t == 'w': c = self.inst['modules'][e][i][D['w'][e][i]]['cost']
                else: c = self.inst['mode_cost'][e][i][D['z'][e][i]]
                sc.append(c / (thr.get((e, i), 0.0) + 1e-3))
            order = np.argsort(-np.array(sc) + 1e-9 * self.rng.random(len(sc)))
            pick = [act[j] for j in order[:n]]
        else:   # echelon shake
            e = ECH[self.rng.integers(len(ECH))]
            fac = [a for a in act if a[1] == e]
            if not fac: fac = act
            k = max(1, int(round(self.phi * len(fac))))
            pick = [fac[j] for j in self.rng.choice(len(fac), size=min(k, len(fac)), replace=False)]
        for el in pick:
            self.remove(D, el)
        return D, len(pick)

    # ------------------------------------------------------------------ repair operators
    def benefit_by_duals(self, D, el, dual, x=None):
        """Benefit estimate = sum_s |shadow price| x min(added capacity, shortage of the echelon in s
        + 25 % of the added capacity) - added fixed cost.  The cap prevents the linear (dual) estimate
        from crediting capacity beyond what is missing."""
        t, e, i = el
        inst = self.inst
        need = self.need_fwd if e in ('M', 'D') else self.need_rev
        def mv_cap(rows_, dcap):
            if not len(rows_) or dcap <= 0: return 0.0
            v = np.maximum(0.0, -dual[rows_])
            sc = np.array([self.scen_of_row[r] for r in rows_])
            eff = np.minimum(dcap, need[sc] + 0.25 * dcap)
            return float((v * eff).sum())
        mv = None
        if t == 'y':
            if e == 'M':
                q = self.inst['current_mode'][e][i]
                gain = mv_cap(self.prodrows['M', i], inst['cap']['M_prod'][i][q]) + mv_cap(self.remrows['M', i], inst['cap']['M_rem'][i][q])
            elif e == 'R':
                gain = mv_cap(self.caprows['R', i], inst['cap']['R'][i][0])
            else:
                gain = mv_cap(self.caprows[e, i], inst['cap'][e][i])
            dc_ = self.fixed_item_cost(e, i)
            return gain - dc_, None, max(dc_, 1e-3)
        if t == 'w':
            cur = D['w'][e][i]
            oldc = inst['modules'][e][i][cur]['cost'] if cur >= 0 else 0.0
            best, bg = -np.inf, None
            for g in range(cur + 1, self.G):          # any higher module level
                mod = inst['modules'][e][i][g]
                if e == 'M':
                    dp = mod['dprod'] - (inst['modules'][e][i][cur]['dprod'] if cur >= 0 else 0.0)
                    dr = mod['drem'] - (inst['modules'][e][i][cur]['drem'] if cur >= 0 else 0.0)
                    gain = mv_cap(self.prodrows['M', i], dp) + mv_cap(self.remrows['M', i], dr)
                else:
                    dc = mod['dcap'] - (inst['modules'][e][i][cur]['dcap'] if cur >= 0 else 0.0)
                    gain = mv_cap(self.caprows[e, i], dc)
                val = gain - (mod['cost'] - oldc)
                if val > best: best, bg, bcost = val, g, max(mod['cost'] - oldc, 1e-3)
            return (best, bg, bcost) if bg is not None else (-np.inf, None, 1.0)
        # mode change
        best, bq = -np.inf, None
        qc = D['z'][e][i]
        for q, a in enumerate(inst['mode_allowed'][e][i]):
            if not a or q == qc: continue
            if e == 'M':
                gain = mv_cap(self.prodrows['M', i], inst['cap']['M_prod'][i][q] - inst['cap']['M_prod'][i][qc]) \
                    - mv_cap(self.prodrows['M', i], inst['cap']['M_prod'][i][qc] - inst['cap']['M_prod'][i][q]) \
                    + mv_cap(self.remrows['M', i], inst['cap']['M_rem'][i][q] - inst['cap']['M_rem'][i][qc]) \
                    - mv_cap(self.remrows['M', i], inst['cap']['M_rem'][i][qc] - inst['cap']['M_rem'][i][q])
            else:
                dq = inst['cap']['R'][i][q] - inst['cap']['R'][i][qc]
                gain = mv_cap(self.caprows['R', i], dq) - mv_cap(self.caprows['R', i], -dq) \
                    + float(np.maximum(0.0, -dual[self.qualrows['R', i]]).sum()) * (self.inst['beta'][q] - self.inst['beta'][qc]) * 0.87 * inst['cap']['R'][i][q] * 0.5
            dcm = inst['mode_cost'][e][i][q] - inst['mode_cost'][e][i][qc]
            gain -= dcm
            if gain > best: best, bq, bcost = gain, q, max(abs(dcm), 1e-3)
        return (best, bq, bcost) if bq is not None else (-np.inf, None, 1.0)

    def repair(self, op, D, n_removed):
        D = copy_design(D)
        n = max(0, n_removed + int(self.rng.integers(-1, 2)))
        if op == 'dual-greedy':
            # greedy capacity restoration: insert the element with the largest dual-estimated benefit,
            # re-solve the recourse LP to refresh the shadow prices, repeat while the benefit is positive
            for _ in range(max(n, 1) + 3):
                cand = self.inactive_elements(D)
                if not cand: break
                rr = self.evaluate(D, duals=True); dual = rr['dual']; xx = rr['x']
                self.need_fwd = np.array([xx[c].sum() for c in self.ucols]); self.need_rev = np.array([xx[c].sum() for c in self.vcols])
                bs = [self.benefit_by_duals(D, el, dual) for el in cand]
                # rank by net benefit per unit of added fixed cost (cheap, effective capacity first)
                score = [b_[0] / b_[2] if b_[0] > 0 else -np.inf for b_ in bs]
                j = int(np.argmax(score))
                if not np.isfinite(score[j]): break
                self.insert(D, cand[j], bs[j][1])
            return D
        cand = self.inactive_elements(D)
        if not cand or n == 0: return D
        if op == 'random':
            pick = [cand[j] for j in self.rng.choice(len(cand), size=min(n, len(cand)), replace=False)]
        elif op == 'proximity':
            sc = [self.prox[e, i] if t == 'y' else self.prox[e, i] * 0.8 for (t, e, i) in cand]
            pick = [cand[j] for j in np.argsort(np.array(sc) + 1e-6 * self.rng.random(len(sc)))[:n]]
        else:   # capacity per cost
            sc = []
            for (t, e, i) in cand:
                if t == 'y': sc.append(self.basecap[e, i] / max(self.fixed_item_cost(e, i), 1e-3))
                elif t == 'w':
                    g = D['w'][e][i] + 1; sc.append(self.inst['modules'][e][i][g]['dcap'] / self.inst['modules'][e][i][g]['cost'])
                else: sc.append(0.5 * self.basecap[e, i] / max(1e-3, max(self.inst['mode_cost'][e][i])))
            pick = [cand[j] for j in np.argsort(-np.array(sc) + 1e-9 * self.rng.random(len(sc)))[:n]]
        for el in pick:
            self.insert(D, el)
        return D

    # ------------------------------------------------------------------ clean-up (unused capacity)
    def cleanup(self, D, x):
        thr = self.throughput(x)
        D2 = copy_design(D); changed = False
        for e in ECH:
            for i in range(self.nE[e], self.nF[e]):
                if D2['y'][e][i] == 1 and thr.get((e, i), 0.0) < 1e-6:
                    self.remove(D2, ('y', e, i)); changed = True
            for i in range(self.nE[e]):
                g = D2['w'][e][i]
                if D2['y'][e][i] == 1 and g >= 0:
                    vals = x[self.thr[e, i]].reshape(self.nS, -1).sum(1) if (e, i) in self.thr else np.zeros(self.nS)
                    peak = vals.max()
                    base = self.basecap[e, i] * (self.inst['cap']['M_prod'][i][D2['z'][e][i]] / self.inst['cap']['M'][i] if e == 'M' else 1.0)
                    if e == 'R': base = self.inst['cap']['R'][i][D2['z'][e][i]]
                    if peak <= base + 1e-6:
                        D2['w'][e][i] = -1; changed = True
        return D2, changed

    # ------------------------------------------------------------------ local search (drop / downgrade)
    def neighbours(self, D):
        """Flip neighbourhood: open/close any facility, change any expansion level, change any mode."""
        nb = []
        inst = self.inst
        for e in ECH:
            for i in range(self.nF[e]):
                if D['y'][e][i] == 0:
                    if i >= self.nE[e] and not self.cfg.get('allow_opening', True): continue
                    nb.append(('open', e, i, None))
                else:
                    if not (i < self.nE[e] and not self.cfg.get('allow_closure', True)):
                        nb.append(('close', e, i, None))
                    if i < self.nE[e] and self.cfg.get('allow_expansion', True):
                        for g in range(-1, self.G):
                            if g != D['w'][e][i]: nb.append(('w', e, i, g))
                    if e in ('M', 'R'):
                        for q, al in enumerate(inst['mode_allowed'][e][i]):
                            if al and q != D['z'][e][i]:
                                if i < self.nE[e] and not self.cfg.get('allow_reconfig', True): continue
                                nb.append(('z', e, i, q))
            # swap moves within the echelon (close an open facility, open a closed one)
            opn = [i for i in range(self.nF[e]) if D['y'][e][i] == 1 and not (i < self.nE[e] and not self.cfg.get('allow_closure', True))]
            cls = [j for j in range(self.nF[e]) if D['y'][e][j] == 0 and not (j >= self.nE[e] and not self.cfg.get('allow_opening', True))]
            for i in opn:
                for j in cls:
                    nb.append(('swap', e, i, j))
        return nb

    def apply(self, D, mv):
        Dn = copy_design(D); t, e, i, v = mv
        if t == 'open': self.insert(Dn, ('y', e, i))
        elif t == 'close': self.remove(Dn, ('y', e, i))
        elif t == 'swap':
            self.remove(Dn, ('y', e, i)); self.insert(Dn, ('y', e, v))
        elif t == 'w': Dn['w'][e][i] = v
        else: Dn['z'][e][i] = v
        return Dn

    def local_search(self, D, f, max_moves=150, max_evals=None):
        """First-improvement descent over a randomly ordered (sampled) flip neighbourhood.
        Stops at a sampled local optimum or after `max_evals` evaluations (default 4*max_moves)."""
        budget = 4 * max_moves if max_evals is None else max_evals
        used = 0
        while True:
            nb = self.neighbours(D)
            order = list(self.rng.permutation(len(nb))[:max_moves])
            # compound moves: pairs of single moves (sampled), to cross small cost barriers
            pairs = [(int(a_), int(b_)) for a_, b_ in self.rng.integers(0, len(nb), size=(max_moves // 3, 2)) if a_ != b_]
            moves = [(j,) for j in order] + pairs
            improved = False
            for mv_ in moves:
                if used >= budget:
                    return D, f
                Dn = D
                try:
                    for j in mv_:
                        Dn = self.apply(Dn, nb[j])
                except Exception:
                    continue
                fn = self.evaluate(Dn)['obj']; used += 1
                if fn < f - 1e-7:
                    D, f = Dn, fn; improved = True
                    break
            if not improved:
                return D, f

    # ------------------------------------------------------------------ initial solution
    def initial(self):
        if self.init == 'empty':
            return empty_design(self.inst)
        _, x, meta = solve_lp_relaxation(self.inst, self.cfg)
        vm = meta['vm']; D = empty_design(self.inst)
        for (e, i), j in vm['y'].items():
            D['y'][e][i] = 1 if x[j] > 1e-2 else 0
        for e in ECH:
            for i in range(self.nE[e]):
                if D['y'][e][i]:
                    ws = [x[vm['w'][e, i, g]] for g in range(self.G)]
                    if sum(ws) > 1e-2: D['w'][e][i] = int(np.argmax(ws))
        for e in ('M', 'R'):
            for i in range(self.nF[e]):
                zs = [x[vm['z'][e, i, q]] for q in range(len(self.inst['modes'][e]))]
                D['z'][e][i] = int(np.argmax(zs))
        return D

    # ------------------------------------------------------------------ main loop
    def run(self):
        t0 = time.time()
        cur = self.initial()
        r = self.evaluate(cur, duals=True); x = r['x']
        cur, ch = self.cleanup(cur, x)
        if ch:
            r = self.evaluate(cur, duals=True); x = r['x']
        fcur = r['obj']; self.f_init = fcur
        cur, fcur = self.local_search(cur, fcur, self.ls_moves_init)
        r = self.evaluate(cur, duals=True); x = r['x']
        best, fbest = copy_design(cur), fcur
        state = dict(thr=self.throughput(x))
        T0 = self.T0_frac * abs(fcur) / math.log(2.0); T = T0
        cool = self.T_end_ratio ** (1.0 / max(self.max_iter, 1))
        time_based = self.max_iter >= 10 ** 5      # pure time budget: cool with elapsed time instead
        wD, wR = np.ones(len(DESTROY)), np.ones(len(REPAIR))
        sD, sR = np.zeros(len(DESTROY)), np.zeros(len(REPAIR))
        uD, uR = np.zeros(len(DESTROY)), np.zeros(len(REPAIR))
        stats = {('D', o): [0, 0] for o in DESTROY}; stats.update({('R', o): [0, 0] for o in REPAIR})
        hist = [(0, time.time() - t0, fbest, fcur)]
        seen = set()
        it = 0
        while it < self.max_iter and time.time() - t0 < self.time_limit:
            it += 1
            dj = self.rng.choice(len(DESTROY), p=wD / wD.sum()); rj = self.rng.choice(len(REPAIR), p=wR / wR.sum())
            Dn, nrem = self.destroy(DESTROY[dj], cur, state)
            Dn = self.repair(REPAIR[rj], Dn, nrem)
            key = design_key(Dn)
            rr = self.evaluate(Dn, duals=True); fnew = rr['obj']
            Dc, ch = self.cleanup(Dn, rr['x'])
            if ch:
                rc = self.evaluate(Dc, duals=True)
                if rc['obj'] <= fnew: Dn, rr, fnew = Dc, rc, rc['obj']
            score = 0.0
            if fnew < fbest * (1.0 + self.ls_trigger):
                Dl, fl = self.local_search(Dn, fnew, self.ls_moves)
                if fl < fnew - 1e-7:
                    Dn, fnew = Dl, fl; rr = self.evaluate(Dn, duals=True)
            if fnew < fbest - 1e-7:
                best, fbest = copy_design(Dn), fnew; score = self.scores[0]
                cur, fcur = Dn, fnew; state['thr'] = self.throughput(rr['x'])
                stats[('D', DESTROY[dj])][1] += 1; stats[('R', REPAIR[rj])][1] += 1
            elif fnew < fcur - 1e-7:
                cur, fcur = Dn, fnew; state['thr'] = self.throughput(rr['x'])
                score = self.scores[1] if key not in seen else 0.0
            elif self.rng.random() < math.exp(-(fnew - fcur) / max(T, 1e-12)):
                cur, fcur = Dn, fnew; state['thr'] = self.throughput(rr['x'])
                score = self.scores[2] if key not in seen else 0.0
            seen.add(key)
            stats[('D', DESTROY[dj])][0] += 1; stats[('R', REPAIR[rj])][0] += 1
            sD[dj] += score; sR[rj] += score; uD[dj] += 1; uR[rj] += 1
            if it % self.segment == 0:
                for w_, s_, u_ in ((wD, sD, uD), (wR, sR, uR)):
                    m_ = u_ > 0
                    w_[m_] = w_[m_] * (1 - self.reaction) + self.reaction * s_[m_] / u_[m_]
                    w_[:] = np.maximum(w_, 0.05)
                    s_[:] = 0; u_[:] = 0
            if time_based:
                T = T0 * self.T_end_ratio ** min(1.0, (time.time() - t0) / self.time_limit)
            else:
                T *= cool
            hist.append((it, time.time() - t0, fbest, fcur))
            if self.verbose and it % 25 == 0:
                print(f'it {it:4d}  t={time.time()-t0:7.1f}s  best={fbest:.3f}  cur={fcur:.3f}  T={T:.4f}')
        self.history = hist; self.stats = stats; self.weights = (wD.copy(), wR.copy())
        return dict(design=best, obj=fbest, time=time.time() - t0, iters=it, init_obj=self.f_init,
                    n_eval=self.ev.n_eval, t_eval=self.ev.t_eval)
