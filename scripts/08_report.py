"""Builds the LaTeX tables and the figures of the paper from the CSV/JSON results."""
import sys, os, json, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src')); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from dfrclsc.instance import load
from dfrclsc.data_io import ROOT
from dfrclsc.fuzzy import nec_geq, mul
from configs import STRATEGIES
R = os.path.join(ROOT, 'results'); T = os.path.join(R, 'tables'); F = os.path.join(R, 'figures')
os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'legend.fontsize': 7})
inst = load(os.path.join(ROOT, 'instances', 'ontario_2030.json'))
LABEL = {c: l for c, l, _ in STRATEGIES}
def w(name, s):
    open(os.path.join(T, name), 'w').write(s)

# ---------------------------------------------------------------- forecasting table
acc = pd.read_csv(os.path.join(T, 'forecast_accuracy.csv'))
g = json.load(open(os.path.join(ROOT, 'data', 'processed', 'demand_growth_tfn.json')))
lines = []
for m in acc['model'].unique():
    a = acc[(acc.model == m) & (acc.window == '2020-01 to 2026-09')].iloc[0]; b = acc[(acc.model == m) & (acc.window == '2022-01 to 2026-09')].iloc[0]
    lines.append(f"{m} & {a.RMSE:.1f} & {a.MAE:.1f} & {a.MAPE:.2f} & {b.RMSE:.1f} & {b.MAE:.1f} & {b.MAPE:.2f} \\\\")
w('tab_forecast.tex', '\n'.join(lines) + '\n')

# ---------------------------------------------------------------- scenario table
rows = []
for s in inst['scenarios']:
    Dt = [sum(dk[v] for dk in s['D']) for v in range(3)]
    Rt = [s['alpha'][v] * Dt[v] for v in range(3)]
    rows.append(f"{s['name']} & {s['prob']:.4f} & ({Dt[0]:.1f}, {Dt[1]:.1f}, {Dt[2]:.1f}) & ({s['alpha'][0]:.3f}, {s['alpha'][1]:.3f}, {s['alpha'][2]:.3f}) & ({Rt[0]:.1f}, {Rt[1]:.1f}, {Rt[2]:.1f}) & "
                f"{sum(nec_geq(dk, 0.8) for dk in s['D']):.1f} & {sum(nec_geq(mul(s['alpha'], dk), 0.8) for dk in s['D']):.1f} \\\\")
w('tab_scenarios.tex', '\n'.join(rows) + '\n')

# ---------------------------------------------------------------- strategy table
st = pd.read_csv(os.path.join(R, 'case_strategies.csv'))
keep = ['SQ', 'DET', 'DET-H', 'STO', 'ROB', 'ROB-L1', 'ROB-L2', 'ETA50', 'ETA95', 'OM05', 'LOC', 'EXP', 'REC', 'NOPEN']
rows = []
for c in keep:
    r = st[st.code == c].iloc[0]
    nn = eval(r.n_new); 
    own = '--' if pd.isna(r.own_obj) else f'{r.own_obj:.1f}'
    rows.append(f"{c} & {own} & {r.robust_obj:.1f} & {r.fixed:.1f} & {sum(nn.values())} & {r.n_modules} & {r.n_reconf} & {r.exp_unmet:.2f} & {r.exp_uncollected:.2f} & {r.exp_closed_loop:.1f} \\\\")
w('tab_strategies.tex', '\n'.join(rows) + '\n')
rows = []
for c in keep:
    r = st[st.code == c].iloc[0]
    rows.append(f"{c} & {r.oos_mean:.1f} & {r.oos_std:.1f} & {r.oos_p95:.1f} & {r.oos_cvar95:.1f} & {r.oos_unmet:.2f} & {r.oos_uncoll:.2f} & {100*r.oos_p_short:.1f} \\\\")
w('tab_oos.tex', '\n'.join(rows) + '\n')

# ---------------------------------------------------------------- design table (ROB vs DET vs LOC)
des = json.load(open(os.path.join(R, 'case_designs.json')))
def describe(code):
    D = des[code]; out = {}
    for e, nm in (('M', 'Plants'), ('D', 'DCs'), ('C', 'Collectors'), ('R', 'Processors')):
        names = inst['sets'][e + 'E'] + inst['sets'][e + 'N']; nE = len(inst['sets'][e + 'E'])
        items = []
        for i, n in enumerate(names):
            if D['y'][e][i] == 0:
                continue
            tag = n.replace('-Niagara gateway', ' gw.').replace('Greater ', '')
            if i >= nE: tag = '\\textbf{' + tag + '}*'
            if i < nE and D['w'][e][i] >= 0: tag += f"$^{{+{int(100*[0.2,0.35,0.5][D['w'][e][i]])}\\%}}$"
            if e in ('M', 'R') and D['z'][e][i] != inst['current_mode'][e][i]:
                tag += ' [' + {('M', 1): 'bal', ('M', 2): 'reman', ('R', 1): 'crumb'}[(e, D['z'][e][i])] + ']'
            items.append(tag)
        out[nm] = ', '.join(items)
    return out
rows = []
for c in ('DET', 'ROB', 'ROB-L1', 'LOC'):
    d = describe(c)
    rows.append(f"\\multirow{{4}}{{*}}{{{c}}} & Plants & {d['Plants']} \\\\\n & DCs & {d['DCs']} \\\\\n & Collectors & {d['Collectors']} \\\\\n & Processors & {d['Processors']} \\\\ \\midrule")
w('tab_designs.tex', '\n'.join(rows).rstrip('\\midrule') + '\n')

# ---------------------------------------------------------------- network map figure
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
coords = inst['coords']
mk = {'M': ('s', '#d62728'), 'D': ('D', '#1f77b4'), 'C': ('^', '#2ca02c'), 'R': ('o', '#9467bd')}
for ax, code in zip(axs, ('DET', 'ROB')):
    D = des[code]
    for k, n in enumerate(inst['sets']['K']):
        la, lo = coords[n]; ax.scatter(lo, la, s=4 + 60 * inst['demand_base'][k] / max(inst['demand_base']), c='0.75', zorder=1)
    for e, (m, col) in mk.items():
        names = inst['sets'][e + 'E'] + inst['sets'][e + 'N']; nE = len(inst['sets'][e + 'E'])
        for i, n in enumerate(names):
            la, lo = coords[n]; off = {'M': (0, 0), 'D': (0.12, 0.08), 'C': (-0.12, 0.08), 'R': (0.0, -0.13)}[e]
            if D['y'][e][i] == 1:
                face = col if i < nE else 'white'
                ax.scatter(lo + off[0], la + off[1], marker=m, s=46, facecolor=face, edgecolor=col, linewidth=1.4, zorder=3)
                if i < nE and D['w'][e][i] >= 0:
                    ax.scatter(lo + off[0], la + off[1], marker=m, s=110, facecolor='none', edgecolor='k', linewidth=0.6, zorder=2)
            else:
                ax.scatter(lo + off[0], la + off[1], marker=m, s=18, facecolor='none', edgecolor='0.7', linewidth=0.5, zorder=2)
    ax.set_xlim(-90, -73); ax.set_ylim(41.8, 49.0); ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
    ax.set_title({'DET': '(a) Deterministic redesign (DET)', 'ROB': '(b) Fuzzy robust redesign (ROB)'}[code])
    offs = {'Kingston': (2, 7), 'Napanee': (-34, -11), 'Joliette': (-14, 8), 'Ottawa': (4, -10)}
    for n in ('Toronto', 'Ottawa', 'London', 'Windsor', 'Greater Sudbury', 'Thunder Bay', 'Kingston', 'Napanee', 'Joliette'):
        la, lo = coords[n]; ax.annotate(n.replace('Greater ', ''), (lo, la), fontsize=6, xytext=offs.get(n, (3, -9)), textcoords='offset points', color='0.3')
from matplotlib.lines import Line2D
h = [Line2D([], [], marker=mk[e][0], color='w', markerfacecolor=mk[e][1], markeredgecolor=mk[e][1], label=l, markersize=6) for e, l in (('M', 'Plant'), ('D', 'DC'), ('C', 'Collector'), ('R', 'Processor'))]
h += [Line2D([], [], marker='o', color='w', markerfacecolor='white', markeredgecolor='k', label='Opened candidate (hollow)', markersize=6),
      Line2D([], [], marker='o', color='w', markerfacecolor='none', markeredgecolor='0.7', label='Not used', markersize=4),
      Line2D([], [], marker='o', color='w', markerfacecolor='0.75', label='Market (size = demand)', markersize=6)]
axs[1].legend(handles=h, loc='upper right', fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(F, 'fig_network.pdf')); fig.savefig(os.path.join(F, 'fig_network.png'), dpi=150); plt.close(fig)

# ---------------------------------------------------------------- out-of-sample figure (re-simulate key designs)
from dfrclsc.evaluate import out_of_sample
codes = ['SQ', 'DET', 'DET-H', 'ROB', 'ROB-L1', 'ETA50', 'LOC', 'EXP', 'REC', 'NOPEN']
data = []
for c in codes:
    D = {k: {e: np.array(v) for e, v in des[c][k].items()} for k in des[c]}
    oo = out_of_sample(inst, D, n=500, seed=2026)
    data.append([o['total'] for o in oo])
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.boxplot(data, tick_labels=codes, showfliers=False, whis=(5, 95))
ax.set_ylabel('Annual total cost (MCAD)'); ax.set_title('Out-of-sample total cost (500 draws; whiskers: 5th-95th percentiles)')
fig.tight_layout(); fig.savefig(os.path.join(F, 'fig_oos.pdf')); fig.savefig(os.path.join(F, 'fig_oos.png'), dpi=150); plt.close(fig)

# ---------------------------------------------------------------- F&RDEA table and figure
dea = pd.read_csv(os.path.join(R, 'frdea_results.csv'))
rows = []
for _, r in dea.sort_values('L0.5_rank').iterrows():
    rows.append(f"{r.code if r.code != 'STO' else 'STO/ROB'} & {r.CCR_nominal_noAR:.3f} & {r.CCR_nominal:.3f} & [{r['L0.5_a0.0_EL']:.3f}, {r['L0.5_a0.0_EU']:.3f}] & [{r['L0.5_a0.5_EL']:.3f}, {r['L0.5_a0.5_EU']:.3f}] & {r['L0.5_a1.0_EL']:.3f} & {r['L0.0_index']:.4f} & {r['L0.5_index']:.4f} & {r['L1.0_index']:.4f} & {int(r['L0.5_rank'])} \\\\")
w('tab_dea.tex', '\n'.join(rows) + '\n')
fig, ax = plt.subplots(figsize=(8, 3.2))
dd = dea.sort_values('L0.5_rank')
xs = np.arange(len(dd))
for a, col, off in ((0.0, '#9ecae1', -0.18), (0.5, '#3182bd', 0.0)):
    lo = dd[f'L0.5_a{a}_EL'].values; hi = dd[f'L0.5_a{a}_EU'].values
    ax.vlines(xs + off, lo, hi, color=col, lw=3, label=f'$\\alpha$={a} interval')
ax.plot(xs + 0.18, dd['L0.5_a1.0_EL'], 'D', color='#08519c', ms=4, label='$\\alpha$=1 (crisp)')
ax.plot(xs, dd['L0.5_index'], 'k_', ms=12, label='Ranking index')
ax.set_xticks(xs); ax.set_xticklabels([c if c != 'STO' else 'STO/ROB' for c in dd.code], rotation=0); ax.set_ylabel('Efficiency')
ax.set_title('F&RDEA efficiency intervals ($\\lambda_D$=0.5), DMUs sorted by rank'); ax.legend(ncol=4, loc='lower left')
fig.tight_layout(); fig.savefig(os.path.join(F, 'fig_dea.pdf')); fig.savefig(os.path.join(F, 'fig_dea.png'), dpi=150); plt.close(fig)
print('report part 1 done')

# ---------------------------------------------------------------- sensitivity figure
sens = pd.read_csv(os.path.join(R, 'sensitivity.csv'))
titles = {'lam': '$\\lambda$ (semi-deviation weight)', 'eta': '$\\eta$ (necessity level)', 'omega': '$\\omega$ (model robustness)',
          'beta_crumb': '$\\beta$ of crumb mode', 'pen_v': '$\\psi^v$ (CAD/t)', 'reconfig_cost': 'Reconfiguration cost (multiplier)',
          'expansion_cost': 'Expansion cost (multiplier)', 'demand_shift': 'Demand level (multiplier)'}
fig, axs = plt.subplots(2, 4, figsize=(11, 4.6))
for ax, (pname, ttl) in zip(axs.ravel(), titles.items()):
    d = sens[sens.param == pname]
    xl = [f'{v:g}' for v in d.value]
    x = np.arange(len(d))
    ax.bar(x, d.obj, color='#9ecae1', label='Objective')
    ax.set_ylim(0.85 * d.obj.min(), 1.03 * d.obj.max())
    ax.set_xticks(x); ax.set_xticklabels(xl); ax.set_title(ttl)
    ax2 = ax.twinx(); ax2.plot(x, d.exp_closed_loop, 'o-', color='#d62728', ms=3, label='Closed loop (kt)')
    ax2.plot(x, d.n_new + d.n_modules + d.n_reconf, 's--', color='#2ca02c', ms=3, label='# new sites + modules + reconfig.')
    ax2.set_ylim(0, 45)
    if pname in ('lam', 'beta_crumb'): ax.set_ylabel('Objective (MCAD/yr)')
    if pname in ('demand_shift', 'pen_v'): ax2.set_ylabel('kt/yr  |  count')
h1, l1 = axs[0, 0].get_legend_handles_labels(); h2, l2 = axs[0, 0].get_figure().axes[-8].get_legend_handles_labels() if False else ([], [])
hh = [plt.Rectangle((0, 0), 1, 1, color='#9ecae1'), plt.Line2D([], [], color='#d62728', marker='o', ms=3), plt.Line2D([], [], color='#2ca02c', marker='s', ls='--', ms=3)]
fig.legend(hh, ['Objective (left axis)', 'Expected closed-loop flow (kt/yr, right axis)', 'New sites + modules + reconfigurations (right axis)'], loc='lower center', ncol=3, fontsize=7)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(F, 'fig_sensitivity.pdf')); fig.savefig(os.path.join(F, 'fig_sensitivity.png'), dpi=150); plt.close(fig)
print('sensitivity figure done')

# ---------------------------------------------------------------- benchmark table and ALNS figures
def _cat(stem):
    fs = [os.path.join(R, f'{stem}.csv'), os.path.join(R, f'{stem}_extra.csv')]
    fs = [f_ for f_ in fs if os.path.exists(f_)]
    if not fs: return None
    d = pd.concat([pd.read_csv(f_) for f_ in fs], ignore_index=True)
    key = ['instance', 'seed'] if 'seed' in d.columns else ['instance']
    return d.drop_duplicates(subset=key, keep='first')
be = _cat('bench_exact'); ba = _cat('bench_alns'); bb = _cat('bench_exact_budget')
rows = []
for _, e in be.iterrows():
    a = ba[ba.instance == e.instance]
    if a.empty: continue
    ref = min(e.obj, a.obj.min())            # best known solution
    gb = 100 * (a.obj.min() - ref) / ref; ga = 100 * (a.obj.mean() - ref) / ref; gw = 100 * (a.obj.max() - ref) / ref
    gl = 100 * (a.obj.min() - e.bound) / a.obj.min()
    nm = e.instance.replace('ontario_2030', 'Ontario').replace('_s1', '')
    hb = ''
    if bb is not None and (bb.instance == e.instance).any():
        b_ = bb[bb.instance == e.instance].iloc[0]
        hb = f"{100 * (b_.obj - ref) / ref:.2f}" if np.isfinite(b_.obj) else 'n/a'
    exact_gap = f"{100 * e.gap:.2f}"
    hx = 100 * (e.obj - ref) / ref
    rows.append(f"{nm} & {e.n_bin} & {e.n_var} & {ref:.2f} & {hx:.2f} & {exact_gap} & {e.time:.0f} & {hb} & {gb:.2f} & {ga:.2f} & {gw:.2f} & {gl:.2f} & {a.time_to_best.mean():.0f} \\\\")
w('tab_bench.tex', '\n'.join(rows) + '\n')
# convergence figure for four instances
fig, axs = plt.subplots(1, 4, figsize=(11, 2.8))
for ax, nm in zip(axs, ['ontario_2030', 'B4_s1', 'B8_s1', 'B10_s1']):
    ref = min(be[be.instance == nm].obj.min() if (be.instance == nm).any() else np.inf, ba[ba.instance == nm].obj.min() if (ba.instance == nm).any() else np.inf)
    for f_ in sorted(glob.glob(os.path.join(R, 'alns_hist', f'{nm}_seed*.csv'))):
        h = pd.read_csv(f_)
        sd = int(os.path.basename(f_).split('seed')[-1][:-4])
        init = ba[(ba.instance == nm) & (ba.seed == sd)].init_obj.values[0]
        tt = np.concatenate([[0.0], h.time.values]); yy = np.concatenate([[init], h.best.values])
        ax.step(tt, 100 * (yy - ref) / ref, where='post', lw=1, label=f'seed {sd}')
    ax.axhline(0, color='k', lw=0.6, ls=':')
    ax.set_title(nm.replace('ontario_2030', 'Ontario').replace('_s1', '')); ax.set_xlabel('Time (s)')
axs[0].set_ylabel('Gap to best known (%)'); axs[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(F, 'fig_alns_convergence.pdf')); fig.savefig(os.path.join(F, 'fig_alns_convergence.png'), dpi=150); plt.close(fig)
# operator statistics (aggregated over all runs)
agg = {}
for st_ in ba.stats:
    for k, v in json.loads(st_).items():
        agg.setdefault(k, [0, 0]); agg[k][0] += v[0]; agg[k][1] += v[1]
rows = []
for k, (u, b_) in agg.items():
    t_, o_ = k.split(':', 1)
    rows.append(f"{'Destroy' if t_ == 'D' else 'Repair'} & {o_} & {u} & {b_} & {100 * b_ / max(u, 1):.2f} \\\\")
w('tab_operators.tex', '\n'.join(rows) + '\n')
print('benchmark tables done')
