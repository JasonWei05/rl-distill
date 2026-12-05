"""Section 4 table (tab:scaling-laws): the four compute-optimal power laws and their fit errors.
At every budget from 16k to 2M rollouts where the near-optimal band's peak is bracketed (per_budget): B / lr^2 at the
peak, lr the geometric mean of the near-optimal settings, B = (B / lr^2) lr^2 and U = D / B. With the argument `best`
(best_per_budget; the appendix comparison figure): the single best setting at budgets two per doubling of D. Each
quantity is fit as a power law in D and in C (least squares in log-log, each doubling of D weighted equally). Fit
error: the weighted RMS of the per-budget points around the law, as a percentage (10^rms_log10 - 1). Exponent
intervals: 90% bootstrap over runs (300 resamples).   python table_fits.py [best]"""
import math
import sys

import numpy as np

from ds_fit import near_pts
from fits import ridge_pts
from load import budget_cells, octave, runs


def per_budget(rs):
    """Every budget (16k-2M) where the band's peak is bracketed: B / lr^2 at the peak of a quadratic in log(B / lr^2)
    (fits.ridge_pts), lr the geometric mean of the near-optimal set (ds_fit.near_pts), B = r lr^2, U = D / B."""
    lr = {n: math.exp(np.mean([math.log(c[1]) for c in near])) for n, near in near_pts(rs)}
    out = []
    for n, C, r in ridge_pts(rs):
        if n in lr:
            B = r * lr[n] ** 2
            out.append(dict(D=n, C=C, r=r, lr=lr[n], B=B, U=n / B))
    return out


def best_per_budget(rs, per_doubling=2):
    """At budgets evenly spaced in log D (per_doubling per doubling, the nearest validated budget to each), the single best
    setting by smoothed score among those with at least MIN_UPD updates (a budget needs a third of the runs): its B, lr,
    B / lr^2, U = D / B, and C, its training FLOPs there."""
    cand = {}
    for n, cells in budget_cells(rs):
        k = round(per_doubling * math.log2(n)); d = abs(per_doubling * math.log2(n) - k)
        if d < 0.25 and (k not in cand or d < cand[k][0]):
            B, lr, _, tf = max(cells, key=lambda c: c[2])
            cand[k] = (d, dict(D=n, C=tf * 1e12, r=B / lr ** 2, lr=lr, B=B, U=n / B))
    return [v for _, (_, v) in sorted(cand.items())]


def law(pts, x, y):
    w = octave([p['D'] for p in pts])
    X, Y = np.log10([p[x] for p in pts]), np.log10([p[y] for p in pts])
    k = np.polyfit(X, Y, 1, w=np.sqrt(w))
    rms = math.sqrt(np.average((Y - np.polyval(k, X)) ** 2, weights=w))
    return k[0], 10 ** k[1], 100 * (10 ** rms - 1)


if __name__ == '__main__':
    PB = best_per_budget if 'best' in sys.argv[1:] else per_budget
    pts = PB(runs)
    Q = ('r', 'B', 'lr', 'U')
    R = {(q, x): law(pts, x, q) for q in Q for x in ('D', 'C')}
    keys, rng, bs = list(runs), np.random.default_rng(0), {k: [] for k in R}
    for _ in range(300):
        sub = {(keys[i][0], keys[i][1] * (1 + 1e-9 * j)): runs[keys[i]] for j, i in enumerate(rng.integers(0, len(keys), len(keys)))}
        p2 = PB(sub)
        for k in R:
            bs[k].append(law(p2, k[1], k[0])[0])
    for k, (a, c, e) in R.items():
        lo, hi = np.percentile(bs[k], [5, 95])
        print(f'{k[0]:>2} vs {k[1]}: {c:.3g} x^{a:+.3f}  90% CI [{lo:+.3f}, {hi:+.3f}]  fit error {e:.1f}%')
    print('budgets', len(pts), pts[0]['D'], pts[-1]['D'])
