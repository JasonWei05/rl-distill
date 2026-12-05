#!/usr/bin/env python3
"""Board for TIS r5: 1.7B / 4B group-16 ladders on the v2 `veryhard` band (no 0.6B); same renderer as build.py.

  cd rl-distill-scripts
  python -m analysis.run_board.build_tis_r5 OUT_HTML --plan-root <repo>/.scale_train_supervisors --cache-dir /dev/shm/run-board

Reads W&B (needs WANDB_API_KEY) and the newest S3 checkpoint of every r5 run, see sweep_runs."""
import json
from pathlib import Path

from . import build as B, top5_r3

R5 = 'qwen3-v2-tis-r5-veryhard-20261127'


def configure(plan_root, cache_dir, template_dir=None):
    B.configure(plan_root, cache_dir, template_dir)
    B.SWEEP = B.OPD = B.SUP / R5
    B.EVALS = B.SUP / R5 / 'evals.json'                    # absent: the x32 evals use their own queue
    B.BANDS = [('veryhard', 'Veryhard', '0/8, then ≥1/16')]
    B.SHOWN_BANDS = {b for b, *_ in B.BANDS}
    B.INFIX, B.TEMPLATE, B.COUNT_ABLATION_JOBS, B.SCATTER_SPLIT, B.PATIENCE = 'v2tis', 'board_tpl_r5.html', False, False, 30
    B.NEW_RUNG = {}
    B.SIZES = [('1p7b', '1.7B', [128, 512, 2048, 8192]), ('4b', '4B', [64, 256, 1024, 4096])]
    B.ABL = []
    B.OPD_PAIRS, B.SCATTER_STUDENTS = (('4b', '1p7b'),), ('1p7b',)
    # four rungs per size: the template has three solid colors (slots 0-2) plus purple (slot 6) for the top rung
    B.slot_of = lambda size, mb: [0, 1, 2, 6][dict((k, ms) for k, _, ms in B.SIZES)[size].index(mb)]
    B.sweep_runs = sweep_runs


def _wandb_rows(run_id):
    import wandb
    api = wandb.Api(timeout=60)
    r = api.run(f'rl-distill/DAPO/{run_id}')
    val, rows = {}, {}
    for x in r.history(keys=['val-core/math/acc/mean@16'], samples=100000, pandas=False):
        val[int(x['_step'])] = float(x['val-core/math/acc/mean@16'])
    for x in r.history(keys=B.FLOP_KEYS, samples=100000, pandas=False):
        if all(k in x and x[k] is not None for k in B.FLOP_KEYS):
            rows[int(x['_step'])] = {k: float(x[k]) for k in B.FLOP_KEYS}
    return val, rows


def _s3_es(ckpt_uri):
    b, k = ckpt_uri[5:].split('/', 1)
    s3 = top5_r3.client()
    step = s3.get_object(Bucket=b, Key=f'{k}/latest_checkpointed_iteration.txt')['Body'].read().decode().strip()
    st = json.loads(s3.get_object(Bucket=b, Key=f'{k}/global_step_{step}/validation_early_stopping.json')['Body'].read())['state']
    return [int(st['last_observed_step']), float(st['best_score']), int(st['best_step']), int(st['non_improving_rounds'])]


def sweep_runs(cache):
    """The r5 runs. The devbox reboot of 2026-11-28 killed their supervisors, so the pod-log capture has a gap and two
    finished runs no longer have pods: missing steps are filled from W&B (validation mean@16 and the FLOP-row metrics) and
    the early-stopping state comes from the newest S3 checkpoint; pod logs still win wherever they have a step. The W&B
    rows are cached in <cache dir>/board_wandb_cache.json and reused when W&B is unreachable."""
    out = B.load_sweep(cache)
    wb_cache = B.CACHE_DIR / 'board_wandb_cache.json'
    wb = json.loads(wb_cache.read_text()) if wb_cache.exists() else {}
    for rid, r in out.items():
        run = json.loads((B.SUP / R5 / 'runs' / rid / 'run.json').read_text())
        try:
            v, rows = _wandb_rows(run['wandb_run_id'])
            wb[rid] = {'val': v, 'rows': rows}
        except Exception as e:
            print('WANDB_FILL_FAILED', rid, e)
        c = wb.get(rid, {'val': {}, 'rows': {}})
        val = {int(s): x for s, x in c['val'].items()} | dict(r['val'])
        rows = {int(s): x for s, x in c['rows'].items()}
        last = max(val) if val else 0
        fl = B.cum_flops(r['size'], rows, last, r['g'])
        es = _s3_es(run['checkpoint_s3_uri'])
        r.update(es=es, val=sorted(val.items()), flops=[[s, fl[s], x] for s, x in sorted(val.items()) if s in fl], cum=fl,
                 step=max(last, es[0], r['step']))
    wb_cache.write_text(json.dumps(wb))
    return out


def main():
    a = B.arg_parser(__doc__).parse_args()
    configure(a.plan_root, a.cache_dir, a.template_dir)
    B.build(a.out_html)
    # RL vs OPD at matched essential FLOPs + top-5 x32 section (the r3 board's cmp_r3 / top5_r3, pointed at r5)
    from . import cmp_r3
    cmp_r3.BN = {'veryhard': 'Veryhard'}
    top5_r3.EVDS = ('qwen3-v2-tis-r5-veryhard-eval32-topk-20261130',)
    top5_r3.G4_SUBST = {}
    _res = top5_r3.results
    def _res_students(evds=None):   # the 4B teacher x32 evals (batches 2-3) are not student points; the top-5 table is 0.6B / 1.7B only
        res, d, t = _res(evds)
        return {k: v for k, v in res.items() if v['size'] in ('0p6b', '1p7b')}, d, t
    top5_r3.results = _res_students
    cache = json.loads(B.CACHE.read_text()) if B.CACHE.exists() else {}
    out = Path(a.out_html); page = out.read_text()
    assert '<!--CMP-->' in page
    sec = cmp_r3.section_html(B, cache).replace('Each finished 0.6B / 1.7B student run', 'Each finished 1.7B student run')
    out.write_text(page.replace('<!--CMP-->', sec))


if __name__ == '__main__':
    main()
