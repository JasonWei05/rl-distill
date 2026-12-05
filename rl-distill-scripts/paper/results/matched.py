"""Chess start-matched ablation on B3: the 50M / 100M / 200M bases forward-KL distilled down to the 20M's starting score,
then RL'd (the same B3 ladder) and used as teachers.
  chess_matched_detour.pdf  the 20M and the start-matched 50M student: own RL vs the detour through each larger matched teacher
Data: the chess session's start-matched page (artifact WK1tNDQr6xQ4vs37RbkMpv), extracted to ../data/chess_matched_b3.json.
Usage: python matched.py OUTDIR"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from chess_detour import DATA, MB, MS, TEACHERS, F, fit_axes, pareto, run_best, thin, verdicts

D = json.load(open(DATA / 'chess_matched_b3.json'))
COL = {'20m': ('20M', '#1f1f1f', 'o'), **{t: (n, c, mk) for t, n, c, mk in TEACHERS}}
rl = {k: pareto([(p[0] * F, p[1]) for p in D['rl'][k]]) for k in COL}
runs = [r for r in D['runs'] if r['mb'] == MB and len(r['curve']) > 1]
s0 = {s: float(np.mean([r['curve'][0][2] for r in runs if r['student'] == s])) for s in ('20m', '50m')}
det = lambda t, s: pareto([((r['ttf'] + p[1]) * F, p[2], r['name']) for r in runs if r['teacher'] == t and r['student'] == s
                           for p in r['curve'] if p[0] > 0])


def line(ax, f, k, z, label, rl_style=False):
    c, mk = ('#1f1f1f', 'o') if rl_style else COL[k][1:]  # a student's own direct RL is always black, as in the other figures
    ax.plot([p[0] for p in f], [p[1] for p in f], color=c, lw=0.9, marker=mk, ms=MS[mk], zorder=z, label=label)


def style(ax, rl_s, others):
    ax.axhline(s0['20m'], color='#8a8982', lw=0.7, ls=':', zorder=0, label='before training')
    fit_axes(ax, rl_s, others, s0['20m']); ax.set_xlabel('Training FLOPs')
    ax.grid(axis='y', color='#e6e5e0', lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc='upper left', frameon=False, fontsize=6.5, handlelength=1.8, labelspacing=0.3)


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    print(f'built {D["built"]}, {sum(r["done"] for r in D["runs"])}/{D["planned"]} distillation runs done; start {s0}')
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.5), constrained_layout=True)
    for ax, s, ts in ((axes[0], '20m', ('50m', '100m', '200m')), (axes[1], '50m', ('100m', '200m'))):
        for t in ts:
            for r in runs:
                if r['teacher'] == t and r['student'] == s:
                    ax.plot([(r['ttf'] + p[1]) * F for p in r['curve'] if p[0] > 0], [p[2] for p in r['curve'] if p[0] > 0],
                            color=COL[t][1], lw=0.4, alpha=0.18, zorder=1)
        for t in ts:  # the larger start-matched models' own direct RL, faint: what each teacher reaches
            f = thin(rl[t])
            ax.plot([p[0] for p in f], [p[1] for p in f], color=COL[t][1], lw=0.8, alpha=0.35, zorder=1.5)
        sn = COL[s][0] if s == '20m' else 'start-matched ' + COL[s][0]
        line(ax, thin(rl[s]), s, 3, f'Direct RL ({sn})', rl_style=True)
        for t in ts:
            f = det(t, s)
            line(ax, run_best(f), t, 2, f'{COL[t][0]} teacher → {COL[s][0]}')
            v = verdicts(rl[s], f, s0[s])
            fmt = lambda C: f'{C:.2g}' if C else '-'
            print(f'  {COL[t][0]}->{COL[s][0]}: {v["outcome"]}, crossover {fmt(v["cross"])}, detour leads at {len(v["det_lead"])}'
                  f' of {len(v["Cs"])} budgets, final gap {v["gap"][-1]:+.1f} at {v["Cs"][-1]:.2g}')
        ax.set_title(f'{sn[0].upper() + sn[1:]} student', fontsize=8)
        ax.plot([], [], color='#8a8982', lw=0.8, alpha=0.6, label="Each teacher's own direct RL (faint)")
        style(ax, rl[s], [det(t, s) for t in ts] + [rl[t] for t in ts])
    axes[0].set_ylabel('B3 validation score (%)')
    fig.savefig(OUT / 'chess_matched_detour.pdf'); fig.savefig(OUT / 'chess_matched_detour.png', dpi=200)
