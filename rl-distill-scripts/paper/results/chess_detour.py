"""Chess results: the 20M student's direct RL vs the detour (RL a 50M / 100M / 200M teacher, distill it into the 20M) on
B1-B3, against total training FLOPs (the teacher's RL to its checkpoint + the distillation run).
Data: the chess session's distillation pages (chess_opd.html B1, chess_opd_b2.html, chess_opd_b3.html), their embedded
data extracted to ../data/chess_opd_pages.json (build times in it). RL: the page's Pareto frontier of the 20M 5B ladder.
Usage: python chess_detour.py OUTDIR
writes chess_rl_vs_detour.pdf/.png and chess_rl_vs_detour_50m.pdf/.png (the 50M student), prints the lead / tie /
crossover table"""
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DATA = Path(__file__).resolve().parent.parent / 'data'
D = json.load(open(DATA / 'chess_opd_pages.json'))
BANDS = {'B1': 'B1 (rated 800–1199)', 'B2': 'B2 (1200–1599)', 'B3': 'B3 (1600–1999)'}
TEACHERS = [('50m', '50M', '#257de0', 's'), ('100m', '100M', '#f47230', '^'), ('200m', '200M', '#00b894', 'D')]
MS = {'o': 1.2, 's': 1.1, '^': 1.4, 'D': 1.1}  # frontier markers: points joined directly, as in rl_frontier.pdf
EPS = 1.5  # lead margin in points: 2 x SE of a difference of two validations (300 puzzles x 32 samples: SE <= 0.51)
F = 1e12   # the pages' compute is in TFLOPs
MB = 32    # distillation runs at 32 prompts per step only (the paper's recipe; the mb-128 runs are left out)


def pareto(pts):
    """The best score reached by each compute: the points (x, y[, tag]) that beat every cheaper one."""
    out, best = [], -1.0
    for p in sorted(pts, key=lambda p: p[0]):
        if p[1] > best:
            best = p[1]
            out.append(p)
    return out


def thin(front, per_doubling=4):
    """The frontier's points as drawn: in each 1/per_doubling doubling of compute, only its best (last) point, so that
    runs validating at nearby FLOPs do not crowd the line."""
    out = {}
    for p in front:
        out[math.floor(per_doubling * math.log2(p[0]))] = p
    return list(out.values())


def run_best(front):
    """The detour frontier's points as drawn: of the points from one distillation run (tag), only its best."""
    best = {}
    for p in front:
        best[p[2]] = p  # the frontier rises, so a run's last point is its best
    return sorted(best.values(), key=lambda p: p[0])


def fit_axes(ax, rl, others, s0):
    """Axes that fit the frontiers: x from just before the first frontier point to just past the last frontier point; y from
    just below the lowest of direct RL's first point, the score before training and every other frontier's first point, to
    just above the highest frontier point. The faint runs do not set the range."""
    fronts = [rl] + [f for f in others if f]
    top = max(p[1] for f in fronts for p in f)
    lo = min([rl[0][1], s0] + [f[0][1] for f in fronts])
    pad = 0.05 * (top - lo)
    ax.set_ylim(lo - pad, top + pad)
    ax.set_xscale('log')
    ax.set_xlim(min(f[0][0] for f in fronts) / 1.3, 1.3 * max(f[-1][0] for f in fronts))


def at(front, C, s0):
    v = s0
    for p in front:
        if p[0] <= C:
            v = p[1]
        else:
            break
    return v


def band(b, student='20m', teachers=TEACHERS):
    d = D[b]
    rl = pareto([(p[0] * F, p[1]) for p in d['rl'][student]])
    runs = [r for r in d['runs'] if r['student'] == student and r['mb'] == MB and len(r['curve']) > 1]
    s0 = float(np.mean([r['curve'][0][2] for r in runs]))
    det = {t: pareto([((r['ttf'] + p[1]) * F, p[2], r['name']) for r in runs if r['teacher'] == t for p in r['curve']
                      if p[0] > 0])
           for t, *_ in teachers}
    return rl, det, runs, s0


def verdicts(rl, front, s0, eps=EPS):
    """Per quarter-doubling budget C over the range both cover: RL leads / tie / detour leads (gap vs eps); the outcome at
    the largest budget, the crossover (first C from which RL leads at every larger C) and the parity start."""
    lo, hi = max(rl[0][0], front[0][0]), min(rl[-1][0], front[-1][0])
    Cs = 2 ** (np.arange(math.ceil(4 * math.log2(lo)), math.floor(4 * math.log2(hi)) + 1) / 4)
    gap = np.array([at(rl, C, s0) - at(front, C, s0) for C in Cs])
    state = np.where(gap > eps, 1, np.where(gap < -eps, -1, 0))
    tail = lambda ok: next((Cs[i] for i in range(len(Cs)) if all(ok(s) for s in state[i:])), None)
    outcome = {1: 'crossover', 0: 'parity', -1: 'no crossover'}[int(state[-1])]
    return dict(Cs=Cs, gap=gap, state=state, outcome=outcome, cross=tail(lambda s: s == 1),
                parity=tail(lambda s: s >= 0) if state[-1] == 0 else None,
                det_lead=[C for C, s in zip(Cs, state) if s == -1])


def figure(OUT, student, TEACHERS, fname):
    SN = student.upper()
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.3), constrained_layout=True)
    for ax, b in zip(axes, BANDS):
        rl, det, runs, s0 = band(b, student, TEACHERS)
        for t, _, c, _ in TEACHERS:  # every distillation run, faint
            for r in runs:
                if r['teacher'] == t:
                    ax.plot([(r['ttf'] + p[1]) * F for p in r['curve'] if p[0] > 0], [p[2] for p in r['curve'] if p[0] > 0],
                            color=c, lw=0.4, alpha=0.18, zorder=1)
        for t, _, c, mk in TEACHERS:
            f = run_best(det[t])
            ax.plot([p[0] for p in f], [p[1] for p in f], color=c, lw=0.9, marker=mk, ms=MS[mk], zorder=2)
        ax.plot([p[0] for p in thin(rl)], [p[1] for p in thin(rl)], color='#1f1f1f', lw=0.9, marker='o', ms=MS['o'], zorder=3)
        ax.axhline(s0, color='#8a8982', lw=0.7, ls=':', zorder=0)
        fit_axes(ax, rl, list(det.values()), s0)
        ax.set_title(BANDS[b], fontsize=8)
        ax.set_xlabel('Training FLOPs')
        ax.grid(axis='y', color='#e6e5e0', lw=0.5); ax.set_axisbelow(True)
        print(f'== {b}: start {s0:.1f}, RL frontier {rl[0][1]:.1f} at {rl[0][0]:.2g} -> {rl[-1][1]:.1f} at {rl[-1][0]:.2g}; '
              f'built {D[b]["built"]}, {sum(r["done"] for r in D[b]["runs"])}/{D[b]["planned"]} runs done')
        for t, n, *_ in TEACHERS:
            v = verdicts(rl, det[t], s0)
            fmt = lambda C: f'{C:.2g}' if C else '-'
            sens = {e: verdicts(rl, det[t], s0, e)['cross'] for e in (1.0, 3.0)}
            print(f'  {n}->{SN}: {v["outcome"]:12s} crossover {fmt(v["cross"])} (eps 1: {fmt(sens[1.0])}, eps 3: {fmt(sens[3.0])})'
                  f' parity {fmt(v["parity"])}; detour leads at {len(v["det_lead"])} of {len(v["Cs"])} budgets'
                  + (f' ({fmt(min(v["det_lead"]))}-{fmt(max(v["det_lead"]))}, max lead {-v["gap"].min():.1f})' if v['det_lead'] else '')
                  + f'; final gap {v["gap"][-1]:+.1f} at {v["Cs"][-1]:.2g}')
    axes[0].set_ylabel('Validation score (%)')
    hs = [Line2D([], [], color='#1f1f1f', lw=0.9, marker='o', ms=MS['o'])] + [
        Line2D([], [], color=c, lw=0.9, marker=mk, ms=MS[mk]) for _, _, c, mk in TEACHERS] + [
        Line2D([], [], color='#8a8982', lw=0.7, ls=':')]
    labs = [f'Direct RL ({SN})'] + [f'{n} teacher → {SN}' for _, n, _, _ in TEACHERS] + ['before training']
    fig.legend(hs, labs, loc='outside lower center', ncol=5, frameon=False, fontsize=7)
    fig.savefig(OUT / f'{fname}.pdf'); fig.savefig(OUT / f'{fname}.png', dpi=200)


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    figure(OUT, '20m', TEACHERS, 'chess_rl_vs_detour')
    figure(OUT, '50m', TEACHERS[1:], 'chess_rl_vs_detour_50m')
