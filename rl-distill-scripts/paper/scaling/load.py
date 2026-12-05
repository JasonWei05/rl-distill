"""The 20M-5B B1 batch x lr grid behind Section 4: ../data/20m5b.json (the 20M-5B entry of the chess RL sweep page's
data, stamped 2026-12-03 04:59 UTC; ../README.md), truncated to 2^21 rollouts.
Per run: smoothed score (mean of 3 neighbouring validations), as rls_report.laws does."""
import json
from pathlib import Path

import numpy as np

MAXR, LAW_FROM, MIN_UPD, NEAR = 2 ** 21, 2 ** 14, 16, 1.5
s = json.load(open(Path(__file__).resolve().parent.parent / 'data' / '20m5b.json'))
runs = {}  # (B, lr) -> list of (rollouts, raw, smoothed, tflops)
for b in s['batches']:
    for r in b['runs']:
        if not r or not r['val']:
            continue
        v = [x for x in r['val'] if x[0] <= MAXR]
        raw = [x[1] for x in v]
        sm = [sum(raw[max(0, i - 1):i + 2]) / len(raw[max(0, i - 1):i + 2]) for i in range(len(v))]
        runs[(b['rollouts'], float(r['lr']))] = [(x[0], x[1], sm[i], x[2]) for i, x in enumerate(v)]
S0 = float(np.mean([v[0][1] for v in runs.values() if v[0][0] == 0]))


def budget_cells(rs):
    """Per validated budget n from LAW_FROM rollouts on: (n, [(B, lr, smoothed score, tflops)]), the settings with at
    least MIN_UPD updates by n. A budget counts when a third of the runs (at least 8) have such a validation."""
    need = max(8, len(rs) // 3)
    for n in sorted({x[0] for v in rs.values() for x in v if x[0] >= LAW_FROM}):
        cells = [(B, lr, x[2], x[3]) for (B, lr), v in rs.items() for x in v if x[0] == n and n >= MIN_UPD * B]
        if len(cells) >= need:
            yield n, cells


def octave(n):
    """Weights under which every doubling of n weighs the same."""
    o = np.floor(np.log2(n))
    return 1 / np.array([np.sum(o == k) for k in o])
