"""Section 4 fits on the 20M-5B grid (load.py): the Pareto frontier against training FLOPs and, per budget, where the
near-optimal band peaks in B / lr^2."""
import math

import numpy as np

from load import MIN_UPD, budget_cells


def pareto(rs):
    """The frontier [(FLOPs, smoothed score, B, lr, rollouts)]: among the validations with at least MIN_UPD updates, those
    that beat every cheaper one."""
    pts = sorted((x[3] * 1e12, x[2], B, lr, x[0]) for (B, lr), v in rs.items() for x in v if x[0] >= MIN_UPD * B and x[0] > 0)
    out, best = [], -1
    for p in pts:
        if p[1] > best:
            out.append(p); best = p[1]
    return out


def ridge_pts(rs):
    """Per budget: (rollouts, FLOPs of the best setting, B / lr^2 at the peak of a quadratic in log2(B / lr^2) fit to the
    smoothed scores, a setting's weight falling with its gap to the budget's best). A budget is kept when the quadratic
    has a peak and the grid reaches one doubling of B / lr^2 on each side of it."""
    out = []
    for n, cells in budget_cells(rs):
        top = max(c[2] for c in cells)
        u = np.array([math.log2(B / lr ** 2) for B, lr, _, _ in cells]); z = np.array([c[2] for c in cells])
        q = np.polyfit(u, z, 2, w=np.sqrt(np.exp(-(top - z) / 4)))
        if q[0] >= 0: continue
        pk = -q[1] / (2 * q[0])
        if u.min() <= pk - 1 and u.max() >= pk + 1:
            out.append((n, max(cells, key=lambda c: c[2])[3] * 1e12, 2 ** pk))
    return out
