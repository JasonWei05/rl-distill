"""Validation curves of the extreme small-rung seed reruns (seeds 43 / 44, plan dir `seeds`) against the original seed-42 runs.
Usage: plot_seeds.py OUT.png"""
import sys

import plan_dirs as P
import run_board

CELLS = [('4B, mb 64', 'q3-4b-v2tis-extreme-mb64-g16'), ('1.7B, mb 128', 'q3-1p7b-v2tis-extreme-mb128-g16')]
COL = {'s42': '#4a4a4a', 's43': '#2a78d6', 's44': '#e08a1e'}


def main():
    P.usage(__doc__)
    out = sys.argv[1]
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    runs = run_board.sweep_runs(P.plan_dir('r3'), P.plan_dir('r4'), P.plan_dir('seeds'))
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for i, (title, base) in enumerate(CELLS):
        hi, zoom = 0, []
        for s in ('s42', 's43', 's44'):
            v = runs.get(f'{base}-{s}', {}).get('val') or []
            v = sorted(dict(v).items())
            lab = f'seed {s[1:]}' + (f'  (best {100*max(y for _, y in v):.1f} @{max(v, key=lambda p: p[1])[0]}, step {v[-1][0]})' if v else '  (queued, no data)')
            for a in ax[i]:
                if not v: a.plot([], [], color=COL[s], marker='o', ms=3, label=lab)
                if v: a.plot([x for x, _ in v], [100 * y for _, y in v], color=COL[s], lw=1.6 if s != 's42' else 1.2, marker='o' if s != 's42' else None, ms=3, label=lab)
            if s != 's42' and v: hi = max(hi, v[-1][0])
            zoom.append(v)
        ax[i][0].set_title(f'{title}: full seed-42 run'); ax[i][1].set_title(f'{title}: zoom to rerun steps')
        x1 = max(hi, 50) * 1.15 + 5; ax[i][1].set_xlim(0, x1)
        ys = [100 * y for v in zoom for x, y in v if x <= x1]
        ax[i][1].set_ylim(min(ys) - 0.5, max(ys) + 0.5)
        for a in ax[i]:
            a.set_xlabel('step'); a.set_ylabel('val mean@16 (%)'); a.grid(alpha=.3); a.legend(fontsize=8, loc='lower right')
    fig.suptitle('Extreme band, group 16: seed reruns vs seed 42 (validation every 10 steps)')
    fig.tight_layout(); fig.savefig(out, dpi=130); print('wrote', out)


if __name__ == '__main__':
    main()
