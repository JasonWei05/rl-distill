"""DeepSeek LLM-style laws (arXiv 2401.02954 sec 3.1): power laws through every near-optimal (budget, setting), the
smoothed score within NEAR points of the budget's best; a budget's weight is shared by its near-optimal settings and
each doubling of rollouts weighs the same. lr_opt and B_opt vs rollouts D and training FLOPs C (each setting's own
FLOPs at that budget). Bootstrap over runs. Prints the appendix's robustness numbers (the exponents per fit window).
python ds_fit.py"""
import numpy as np

from load import NEAR, budget_cells, octave, runs


def near_pts(rs):
    """Per budget: (rollouts, the settings within NEAR points of the budget's best smoothed score)."""
    out = []
    for n, cells in budget_cells(rs):
        top = max(c[2] for c in cells)
        out.append((n, [c for c in cells if top - c[2] <= NEAR]))
    return out


def fit(pts, lo, hi):
    pts = [p for p in pts if lo <= p[0] <= hi]
    w = octave([p[0] for p in pts]); res = {}
    X = {'D': [], 'C': []}; Y = {'lr': [], 'B': []}; W = []
    for (n, near), wi in zip(pts, w):
        for B, lr, _, tf in near:
            X['D'].append(n); X['C'].append(tf * 1e12); Y['lr'].append(lr); Y['B'].append(B); W.append(wi / len(near))
    W = np.sqrt(np.array(W))
    for ax in X:
        for k in Y:
            p = np.polyfit(np.log10(X[ax]), np.log10(Y[k]), 1, w=W); res[k, ax] = (p[0], 10 ** p[1])
    return res


if __name__ == '__main__':
    keys = list(runs); rng = np.random.default_rng(0)
    for lo, hi in ((2 ** 14, 2 ** 21), (2 ** 14, 2 ** 20), (2 ** 14, 2 ** 19), (2 ** 17, 2 ** 21), (2 ** 17, 2 ** 20)):
        R = fit(near_pts(runs), lo, hi); bs = {k: [] for k in R}
        for _ in range(300):
            sub = {(keys[i][0], keys[i][1] * (1 + 1e-9 * j)): runs[keys[i]] for j, i in enumerate(rng.integers(0, len(keys), len(keys)))}
            rr = fit(near_pts(sub), lo, hi)
            for k in R: bs[k].append(rr[k][0])
        print(lo, hi, '  '.join(f"{k[0]}~{k[1]}^{v[0]:+.3f} (a={v[1]:.3g}) [{np.percentile(bs[k], 5):+.3f},{np.percentile(bs[k], 95):+.3f}]" for k, v in R.items()))
    pts = near_pts(runs)
    print('geomean lr of near set per budget:', [(n, f"{np.exp(np.mean(np.log([c[1] for c in near]))):.2e}") for n, near in pts if n in (2**14, 2**15, 2**17, 2**19, 2**20, 2**21)])
