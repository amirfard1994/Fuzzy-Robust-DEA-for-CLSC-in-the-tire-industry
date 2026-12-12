"""Redesign strategies evaluated in the case study (DMUs of the F&RDEA stage)."""
STRATEGIES = [
    # code, label, cfg overrides
    ('SQ',    'Status quo (no redesign)',                    None),
    ('DET',   'Deterministic redesign (nominal scenario)',   dict(lam=0.0, eta=0.0, scenarios=[4])),
    ('DET-H', 'Deterministic redesign (high demand)',        dict(lam=0.0, eta=0.0, scenarios=[7])),
    ('STO',   'Stochastic-fuzzy (lambda=0)',                 dict(lam=0.0)),
    ('ROB',   'Fuzzy robust (base case)',                    dict()),
    ('ROB-L1','Fuzzy robust, lambda=1',                      dict(lam=1.0)),
    ('ROB-L2','Fuzzy robust, lambda=2',                      dict(lam=2.0)),
    ('ROB-MAD','Fuzzy robust, MAD deviation',                dict(deviation='mad')),
    ('ETA50', 'Fuzzy robust, eta=0.50',                      dict(eta=0.5)),
    ('ETA95', 'Fuzzy robust, eta=0.95',                      dict(eta=0.95)),
    ('OM05',  'Fuzzy robust, omega=0.5',                     dict(omega=0.5)),
    ('OM2',   'Fuzzy robust, omega=2',                       dict(omega=2.0)),
    ('LOC',   'Location only (no expansion, no reconfig.)',  dict(allow_expansion=False, allow_reconfig=False)),
    ('EXP',   'Location + expansion (no reconfig.)',         dict(allow_reconfig=False)),
    ('REC',   'Location + reconfiguration (no expansion)',   dict(allow_expansion=False)),
    ('NOPEN', 'Brownfield only (no new sites)',              dict(allow_opening=False)),
    ('NCLOSE','No closures allowed',                         dict(allow_closure=False)),
    ('NOFLEX','Brownfield, no expansion/reconfig.',          dict(allow_opening=False, allow_expansion=False, allow_reconfig=False)),
]
