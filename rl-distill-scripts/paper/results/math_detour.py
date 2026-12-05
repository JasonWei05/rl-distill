"""Math results: the Qwen3-1.7B student's direct RL vs the detour (RL the 4B teacher, distill it into 1.7B at 32 prompts per
step) on easy / medium / hard / extreme, against training FLOPs (teacher RL + distillation for the detour).
RL: the split-sample x32 Pareto frontier over the rule checkpoints of the three group-16 batch sizes (seed 42). Detour: each
distillation run's split-sample x32 score (top-3 validation checkpoints), seed-42 teachers only (the extreme seed-43/44
teachers are matched out by their RL FLOPs); faint markers: the detour runs off its frontier.
Data: the TIS rerun board's "Pareto frontier on the checkpoint rule (x32)" section (artifact 5mJzsXRcAjfgfcdZnV5KoM, built
2026-12-03 18:51 UTC), extracted to ../data/math_rule_pareto.json; the faint curves from the same board's
math_curvesf.json, math_curves_steps.json and math_top5.json.   python math_detour.py OUTDIR"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from chess_detour import DATA, MS, fit_axes, pareto, verdicts

E = 1e18  # the board's compute is in EFLOPs
P = {p['title']: p for p in json.load(open(DATA / 'math_rule_pareto.json'))}
BANDS = ['Easy', 'Medium', 'Hard', 'Extreme']
RUNBAND = {'Easy': 'easy', 'Medium': 'hard', 'Hard': 'very_hard', 'Extreme': 'extreme'}  # run ids keep the pre-rename band names
CURVES = json.load(open(DATA / 'math_curvesf.json'))  # RL run -> [[step, FLOPs, val mean@16]]
STEPS = json.load(open(DATA / 'math_curves_steps.json'))  # run -> [[step, val mean@16]], raw
TOP5 = {p['title']: p for p in json.load(open(DATA / 'math_top5.json'))}  # OPD runs' val curves, [[EF, val, step, .]]
T = ('#f47230', '^')  # the 4B teacher, as the 100M teacher in the chess figures


def opd_id(band, mb, step):
    """The seed-42 distillation run from the 4B checkpoint (mb, step): the rule run, or the earlier best-checkpoint run it
    reuses (three teachers)."""
    rb = RUNBAND[band]
    for k in (f'q3-opdr-4b-{rb}-mb{mb}-t{step}-to-1p7b', f'q3-opdt3-4b-{rb}-mb{mb}-to-1p7b-s42-s42t{step}', f'q3-opdt3-4b-{rb}-mb{mb}-to-1p7b-s42'):
        if k in STEPS:
            return k


def panel(band):
    s, t = P[f'1.7B student · {band}'], P[f'4B teacher · {band}']
    rl = sorted((f[0] * E, f[1]) for f in s['front'])
    seed42 = {(q['mb'], q['step']): q['x'] for q in t['pts']}
    # one run per seed-42 teacher checkpoint: the one whose teacher FLOPs are closest to that checkpoint's (the extreme band also
    # has runs from the seed-43 / 44 teachers at the same steps)
    best = {}
    for o in s['opd']:
        k = (o['tmb'], o['tstep'])
        if not o['x4'] and k in seed42:
            d = abs(o['tf'] / seed42[k] - 1)
            if d < 0.05 and (k not in best or d < best[k][0]):
                best[k] = (d, o)
    opd = [o for _, o in best.values()]
    det = pareto([(o['x'] * E, o['y']) for o in opd])
    rl_curves = [[(q[1], 100 * q[2]) for q in CURVES[f'q3-1p7b-v2tis-{RUNBAND[band]}-mb{mb}-g16-s42'] if q[0] > 0]
                 for mb in (128, 512, 2048)]
    # each selected run's raw validation curve (CURVES, by step) placed at its FLOPs: the board's top-5 records give every
    # validation step's cumulative FLOPs (their scores are best-so-far, so only the FLOPs are used)
    cand = [o for o in TOP5[f'1.7B student · {band}']['opd'] if not o['x4']]
    opd_curves = []
    for r in opd:
        m = [o for o in cand if o['tmb'] == r['tmb'] and o['tstep'] == r['tstep']]
        if not m:
            continue
        o = min(m, key=lambda o: abs(o['tf'] / r['tf'] - 1))
        rid = opd_id(band, r['tmb'], r['tstep'])
        if rid is None:
            continue
        at = {q[2]: q[0] * E for q in o['pts']}
        opd_curves.append([(at[st], 100 * v) for st, v in STEPS[rid] if st in at])
    return rl, det, opd, rl_curves, opd_curves


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 2.2), constrained_layout=True)
    for ax, b in zip(axes, BANDS):
        rl, det, opd, rl_curves, opd_curves = panel(b)
        for c in rl_curves:  # faint: the three RL runs' validation curves (mean@16)
            ax.plot(*zip(*c), color='#1f1f1f', lw=0.5, alpha=0.2, zorder=1)
        for c in opd_curves:  # faint: the distillation runs' validation curves, from their teacher's RL FLOPs
            ax.plot(*zip(*c), color=T[0], lw=0.5, alpha=0.25, zorder=1)
        print(b, 'faint curves: RL', len(rl_curves), 'OPD', len(opd_curves), 'of', len(opd))
        ax.plot([p[0] for p in det], [p[1] for p in det], color=T[0], lw=0.9, marker=T[1], ms=MS[T[1]], zorder=2)
        ax.plot([p[0] for p in rl], [p[1] for p in rl], color='#1f1f1f', lw=0.9, marker='o', ms=MS['o'], zorder=3)
        fit_axes(ax, rl, [det], rl[0][1])
        ax.set_title(b, fontsize=8); ax.set_xlabel('Training FLOPs')
        ax.grid(axis='y', color='#e6e5e0', lw=0.5); ax.set_axisbelow(True)
        v = verdicts(rl, det, rl[0][1], eps=2.0)
        lead = [C for C, st in zip(v['Cs'], v['state']) if st == -1]
        print(f'{b}: {len(opd)} OPD runs; RL {rl[0][1]:.1f}->{rl[-1][1]:.1f} at {rl[-1][0]:.2g}; detour best {det[-1][1]:.1f} at {det[-1][0]:.2g}; '
              f'{v["outcome"]}, crossover {v["cross"]:.2g}' if v['cross'] else f'{b}: {v["outcome"]}',
              f'| detour leads at {len(lead)}/{len(v["Cs"])}' + (f' ({min(lead):.2g}-{max(lead):.2g}, max {-v["gap"].min():.1f})' if lead else '')
              + f' | gap at {v["Cs"][-1]:.2g}: {v["gap"][-1]:+.1f} | max RL lead {v["gap"].max():+.1f}')
    axes[0].set_ylabel('Validation accuracy (%)')
    hs = [Line2D([], [], color='#1f1f1f', lw=0.9, marker='o', ms=MS['o']), Line2D([], [], color=T[0], lw=0.9, marker=T[1], ms=MS[T[1]])]
    fig.legend(hs, ['Direct RL (1.7B)', '4B teacher → 1.7B'], loc='outside lower center',
               ncol=2, frameon=False, fontsize=7)
    fig.savefig(OUT / 'math_rl_vs_detour.pdf'); fig.savefig(OUT / 'math_rl_vs_detour.png', dpi=200)
