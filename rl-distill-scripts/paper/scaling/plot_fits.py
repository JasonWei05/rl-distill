"""Appendix figure (DeepSeek LLM Fig. 3 style): at each budget, the compute-optimal B/lr^2, lr, B and updates against
training FLOPs, with every near-optimal setting (within NEAR points of the budget's best) as gray points for lr, B and
updates, the per-budget optimum (table_fits.per_budget) as black points, and the fitted power law (table_fits.law) as a
line; each panel gives the fit's RMS error in log10 and as a percentage.
python plot_fits.py OUTDIR          rl_laws.pdf/.png
python plot_fits.py OUTDIR best     rl_laws_best.pdf/.png: the single best setting per budget, two budgets per doubling"""
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ds_fit import near_pts
from load import octave, runs
from table_fits import best_per_budget, law, per_budget


def main(out_dir, best=False):
    OUT = Path(out_dir); OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    pts = (best_per_budget if best else per_budget)(runs)
    keep = {p['D'] for p in pts}
    near = [(c[3] * 1e12, c[0], c[1], n) for n, cs in near_pts(runs) if n in keep for c in cs]  # (C, B, lr, D) per setting
    PANELS = [('r', r'$B_{\mathrm{opt}}/\eta_{\mathrm{opt}}^2$', None),
              ('lr', r'$\eta_{\mathrm{opt}}$', lambda c: c[2]),
              ('B', r'$B_{\mathrm{opt}}$ (rollouts per update)', lambda c: c[1]),
              ('U', r'$U_{\mathrm{opt}}$ (updates)', lambda c: c[3] / c[1])]
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 4.0), constrained_layout=True)
    for ax, (q, lab, g) in zip(axes.flat, PANELS):
        if g:
            ax.scatter([c[0] for c in near], [g(c) for c in near], s=4, color='#b9b8b1', lw=0, zorder=1)
        ax.scatter([p['C'] for p in pts], [p[q] for p in pts], s=5, color='#1f1f1f', lw=0, zorder=3)
        a, k, e = law(pts, 'C', q)
        xx = np.logspace(math.log10(min(p['C'] for p in pts)), math.log10(max(p['C'] for p in pts)), 50)
        ax.plot(xx, k * xx ** a, color='#d9480f', lw=1.0, zorder=2)
        w = octave([p['D'] for p in pts])
        rms = math.sqrt(np.average([(math.log10(p[q]) - math.log10(k * p['C'] ** a)) ** 2 for p in pts], weights=w))
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_title(lab, fontsize=8)
        ax.text(0.97, 0.05, f'$\\propto C^{{{a:.2f}}}$\nRMS error {rms:.3f} in $\\log_{{10}}$ ({e:.0f}%)', transform=ax.transAxes,
                ha='right', va='bottom', fontsize=7, color='#1f1f1f')
        ax.set_xlabel('Training FLOPs')
        print(q, f'exp {a:.3f} rms_log10 {rms:.3f} pct {e:.1f}')
    name = 'rl_laws_best' if best else 'rl_laws'
    fig.savefig(OUT / f'{name}.pdf'); fig.savefig(OUT / f'{name}.png', dpi=200)


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    main(sys.argv[1], best='best' in sys.argv[2:])
