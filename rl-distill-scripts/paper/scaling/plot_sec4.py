"""Section 4 figures (20M chess model, 5B pretraining tokens, B1 RL set, up to 2M rollouts):
  rl_grid.pdf     batch x lr validation score at 32,768 and 1,048,576 rollouts (DeepSeek LLM Fig. 3 style)
  rl_frontier.pdf every run's smoothed validation curve vs training FLOPs and the Pareto frontier (its error power law is printed, not drawn)
Data: the 20M-5B entry of the sweep page's embedded data (reports/rls_report.py; the entry is stamped 2026-12-03
04:59 UTC), extracted to ../data/20m5b.json.
Usage: python plot_sec4.py OUTDIR"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from fits import pareto
from load import MIN_UPD, NEAR, S0, octave, runs, s


def main(out_dir):
    OUT = Path(out_dir); OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    BS = [b['rollouts'] for b in s['batches']]
    LRS = [float(x) for x in s['lrs']]
    LRLAB = [r'$4\times10^{-5}$', r'$5.7\times10^{-5}$', r'$8\times10^{-5}$', r'$1.1\times10^{-4}$', r'$1.6\times10^{-4}$']
    heat = LinearSegmentedColormap.from_list('heat', ['#eef4fc', '#5598e7', '#104281'])

    # ---- figure 1: the batch x lr grid at two budgets (raw validation score; mean of two seeds where both exist)
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.35), constrained_layout=True)
    for ax, (bud, title) in zip(axes, ((32768, '32,768 rollouts'), (1048576, '1,048,576 rollouts'))):
        M = np.full((len(LRS), len(BS)), np.nan)
        fl = []
        for i, b in enumerate(s['batches']):
            for j, r in enumerate(b['runs']):
                v = [x for x in r['val'] if x[0] == bud] if r else []
                if v:
                    M[j, i] = v[0][1]; fl.append(v[0][2])
        keep = [i for i in range(len(BS)) if not np.isnan(M[:, i]).all()]  # a batch size never run to this budget is left out
        M, bs = M[:, keep], [BS[i] for i in keep]
        lo, hi = np.nanmin(M), np.nanmax(M)
        ax.imshow(np.ma.masked_invalid(M), cmap=heat, vmin=lo - 0.15 * (hi - lo), vmax=hi, origin='lower', aspect='auto')
        for j in range(len(LRS)):
            for i in range(len(bs)):
                if np.isnan(M[j, i]):
                    ax.add_patch(plt.Rectangle((i - .5, j - .5), 1, 1, facecolor='#f3f3f1', edgecolor='white', hatch='////', lw=0))
                    ax.text(i, j, '–', ha='center', va='center', fontsize=7, color='#8a8982')
                    continue
                f = (M[j, i] - lo) / (hi - lo)
                best, near = M[j, i] == hi, hi - M[j, i] <= NEAR
                ax.text(i, j, f'{M[j, i]:.1f}', ha='center', va='center', fontsize=6.8,
                        color='white' if f > 0.55 else '#1f1f1f', fontweight='bold' if best else 'normal')
                if near:
                    ax.add_patch(plt.Rectangle((i - .46, j - .46), .92, .92, fill=False, edgecolor='#d9480f',
                                               lw=1.4 if best else 1.0, ls='-' if best else (0, (2.5, 1.5))))
        ax.set_xlim(-.5, len(bs) - .5); ax.set_ylim(-.5, len(LRS) - .5)
        ax.set_xticks(range(len(bs))); ax.set_xticklabels([f'{b:,}' for b in bs])
        ax.set_yticks(range(len(LRS))); ax.set_yticklabels(LRLAB)
        ax.set_xlabel('Batch size (rollouts per update)')
        ax.set_title(f'{title} (about {np.median(fl) * 1e12:.1e} FLOPs)'.replace('e+16', r'$\times10^{16}$').replace('e+17', r'$\times10^{17}$'), fontsize=8, pad=4)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel('Learning rate')
    fig.savefig(OUT / 'rl_grid.pdf'); fig.savefig(OUT / 'rl_grid.png', dpi=200)

    # ---- figure 2: every run vs training FLOPs, the Pareto frontier and its error power law 100 - S = k C^-alpha
    fr = pareto(runs)
    FIT_FROM = 2 ** 16
    f = [p for p in fr if p[4] >= FIT_FROM]
    x, y = np.log10([p[0] for p in f]), np.log10([100 - p[1] for p in f])
    w = octave([p[0] for p in f]); kfit = np.polyfit(x, y, 1, w=np.sqrt(w))
    alpha, k = -kfit[0], 10 ** kfit[1]
    rms = float(np.sqrt(np.average((np.array([p[1] for p in f]) - (100 - k * (10 ** x) ** -alpha)) ** 2, weights=w)))
    cmap = plt.get_cmap('viridis')
    col = {B: cmap(0.92 * i / (len(BS) - 1)) for i, B in enumerate(BS)}
    fig, ax = plt.subplots(figsize=(3.25, 2.45), constrained_layout=True)
    for (B, lr), v in sorted(runs.items()):
        pts = [(p[3] * 1e12, p[2]) for p in v if p[0] > 0 and p[0] >= MIN_UPD * B]
        if pts:
            ax.plot(*zip(*pts), color=col[B], lw=0.6, alpha=0.55, zorder=1)
    ax.plot([p[0] for p in fr], [p[1] for p in fr], color='#1f1f1f', lw=0.9, marker='o', ms=1.2, zorder=3)
    ax.axhline(S0, color='#8a8982', lw=0.7, ls=':', zorder=0)
    ax.text(2.2e17, S0 - 2.8, 'before RL', fontsize=6.5, color='#8a8982')
    ax.set_xscale('log'); ax.set_ylim(28, 84); ax.set_xlim(1e15, 8e17)
    ax.set_xlabel('Training FLOPs'); ax.set_ylabel('B1 validation pass@1 (%)')
    hs = [Line2D([], [], color=col[B], lw=1.2) for B in BS] + [
        Line2D([], [], color='#1f1f1f', lw=0.9, marker='o', ms=1.2)]
    ls = [f'{B:,}' for B in BS] + ['Pareto frontier']
    leg = ax.legend(hs, ls, fontsize=5.8, ncol=2, frameon=False, loc='upper left', title='Rollouts per update', title_fontsize=6,
                    handlelength=1.6, columnspacing=0.8, labelspacing=0.25)
    leg._legend_box.align = 'left'
    fig.savefig(OUT / 'rl_frontier.pdf'); fig.savefig(OUT / 'rl_frontier.png', dpi=200)
    print(json.dumps({'alpha': alpha, 'k': k, 'rms': rms, 'fit_pts': len(f), 'frontier_pts': len(fr)}))


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    main(sys.argv[1])
