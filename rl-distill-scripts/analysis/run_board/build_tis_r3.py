#!/usr/bin/env python3
"""Board for the Qwen3 v2 TIS sweep (r3: medium + hard, r4: easy + extreme, packed from step 0); same renderer as build.py.

  cd rl-distill-scripts
  python -m analysis.run_board.build_tis_r3 OUT_HTML --plan-root <repo>/.scale_train_supervisors --cache-dir /dev/shm/run-board \
      [--pareto-json FILE]

configure() points build.py at the plan dirs of this board and replaces its run sets: RL runs of r3 + r4 with the two
group-4 extreme cells shown from their seed-43 reruns, and the OPD runs of r3 (1x and 4x), r4 and the rule-teacher plan.
After the page is built, cmp_r3.section_html fills <!--CMP--> (RL vs OPD at matched FLOPs, top-5 x32, Pareto section)."""
import json, re
from pathlib import Path

from . import build as B

R3, R4 = 'qwen3-v2-tis-r3-20261112', 'qwen3-v2-tis-r4-20261120'
ABL = 'qwen3-v2-tis-r4-g4abl-20261121'
OPDRULE = 'qwen3-v2-tis-opdrule-20261202'   # OPD from every 4B rule-checkpoint teacher
# The smallest-batch (group-4) extreme cells show the seed-43 LR 1e-6 reruns from the ablation dir instead of the seed-42 runs.
# The entry keeps the seed-42 key / id so every grid, panel and g4 lookup stays unchanged; `shown_id` and `seed_note` record
# what is shown. top5_r3 applies the same alias to the x32 results.
G4_SUBST = {'q3-4b-v2tis-extreme-mb16-g4-s42': 'q3-4b-v2tis-extreme-mb16-g4-s43',
            'q3-1p7b-v2tis-extreme-mb32-g4-s42': 'q3-1p7b-v2tis-extreme-mb32-g4-s43'}


def configure(plan_root, cache_dir, template_dir=None):
    B.configure(plan_root, cache_dir, template_dir)
    B.SWEEP = B.OPD = B.SUP / R3
    B.EVALS = B.SUP / 'qwen3-v2-tis-r3-eval32-20261112' / 'evals.json'
    # v2 layout since 2026-11-20: easy 4-8/8, medium 2-3/8 (= r3 `hard` questions), hard 1/8 (= r3 `very_hard`), extreme 0/8.
    # Internal keys stay the run's difficulty string; only the display names change. r4 adds 1.7B / 4B runs on easy and
    # extreme (no 0.6B: those grid cells show 'not planned').
    B.BANDS = [('easy', 'Easy', '4–8/8'), ('hard', 'Medium', '2–3/8'), ('very_hard', 'Hard', '1/8'), ('extreme', 'Extreme', '0/8')]
    B.SHOWN_BANDS = {b for b, *_ in B.BANDS}
    B.INFIX, B.TEMPLATE, B.COUNT_ABLATION_JOBS, B.SCATTER_SPLIT = 'v2tis', 'board_tpl_r3.html', False, False
    # smallest rung at group size 4: 0.6B mb64, 1.7B mb32, 4B mb16 (same prompts as the g16 smallest rung)
    B.NEW_RUNG = {'0p6b': 64, '1p7b': 32, '4b': 16}
    B.SIZES = [('0p6b', '0.6B', [64, 256, 1024, 4096]), ('1p7b', '1.7B', [32, 128, 512, 2048]), ('4b', '4B', [16, 64, 256, 1024])]
    B.sweep_runs, B.opd_runs = sweep_runs, opd_runs


class _Runs(dict):   # grid lookups for size x band combos that were never planned (0.6B easy / extreme)
    def __missing__(self, k):
        size = k.split('-')[1]
        return dict(id=k, size=size, band='', mb=0, g=16, status='NOT PLANNED' if size == '0p6b' else 'NOT LAUNCHED YET', job=None, gpus=0,
                    wandb=None, borrow=size != '4b',
                    es=None, val=[], flops=[], cum={}, step=0)


def sweep_runs(cache):
    out = _Runs(B.load_sweep(cache))
    if (B.SUP / R4 / 'runs').exists():
        out.update(B.load_sweep(cache, B.SUP / R4))
    group_of = B.group_of
    B.group_of = lambda rid: int(re.search(r'-g(\d+)-', rid).group(1))   # ablation ids may carry -lr5e7- before the seed
    try:
        abl = B.load_sweep(cache, B.SUP / ABL)
    finally:
        B.group_of = group_of
    for shown, sub in G4_SUBST.items():
        if sub in abl:
            out[shown] = dict(abl[sub], id=shown, shown_id=sub, seed_note='seed 43')
    return out


def opd_runs(cache):
    out = B.load_opd(cache)
    out.update(B.load_opd(cache, plan='opd_plan_x4.json'))   # second r3 OPD set at 4x batch (watch_opd_x4.py)
    out.update(B.load_opd(cache, B.SUP / R4))                # the r4 watcher writes 1x and 4x runs to one opd_plan.json
    # r4 refresh OPD runs (watch_opd.py) carry a -<seed>t<step> suffix after -s42; per teacher cell show only the newest one
    # (plan order), so a continued or substituted teacher's OPD replaces the old one on the board and in evals.
    newest = {}
    shown_teachers = set(G4_SUBST.values())
    for rid, r in out.items():
        cell = rid.split('-s42')[0]
        cur = newest.get(cell)
        # in a G4_SUBST cell, an OPD run from the substituted (shown) teacher wins over any later one from the seed-42 teacher
        if cur is None or not (out[cur]['teacher'] in shown_teachers and r['teacher'] not in shown_teachers):
            newest[cell] = rid
    out = {rid: r for rid, r in out.items() if newest[rid.split('-s42')[0]] == rid}
    # rule-teacher OPD runs share the teacher cell with the best_hf-teacher runs, so they are added after the newest-per-cell
    # filter as extra points instead of replacing those runs
    out.update(B.load_opd(cache, B.SUP / OPDRULE, 'opd_plan.json'))
    return out


def main():
    ap = B.arg_parser(__doc__)
    ap.add_argument('--pareto-json', help='also write the Pareto panels (the page data at @@PDATA@@) to this file')
    a = ap.parse_args()
    configure(a.plan_root, a.cache_dir, a.template_dir)
    from . import cmp_r3, pareto_r3
    cmp_r3.PARETO, pareto_r3.PANELS_JSON = True, a.pareto_json
    B.build(a.out_html)
    cache = json.loads(B.CACHE.read_text()) if B.CACHE.exists() else {}
    out = Path(a.out_html)
    page = out.read_text()
    assert '<!--CMP-->' in page
    out.write_text(page.replace('<!--CMP-->', cmp_r3.section_html(B, cache)))


if __name__ == '__main__':
    main()
