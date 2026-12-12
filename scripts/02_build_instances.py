"""Builds the Ontario case instance and the synthetic benchmark instances (JSON)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from dfrclsc.instance import build_case, generate_synthetic, save, SIZES
from dfrclsc.data_io import ROOT
os.makedirs(os.path.join(ROOT, 'instances'), exist_ok=True)
case = build_case()
save(case, os.path.join(ROOT, 'instances', 'ontario_2030.json'))
rows = []
for sz in SIZES:
    for seed in (1, 2):
        inst = generate_synthetic(sz, seed)
        save(inst, os.path.join(ROOT, 'instances', f'{sz}_s{seed}.json'))
print('instances written:', len(os.listdir(os.path.join(ROOT, 'instances'))))
print('case base demand (kt):', round(sum(case['demand_base']), 2), 'growth TFN:', [round(g, 4) for g in case['growth_tfn']])
