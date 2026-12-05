"""RL Pareto frontier on the paper checkpoint rule for the TIS r3 / r4 board, with the OPD students.

RL points: the x32 eval of every rule checkpoint of each group-16 seed-42 run
(<plan root>/qwen3-v2-tis-pareto-eval32-20261201/plan-rule-*.json), each placed at its own cumulative RL FLOPs instead of one
point per run. Frontier at budget F = 2-fold split-sample estimate over all evaluated checkpoints of the band x size with
FLOPs <= F (pick on samples 1-16, score on 17-32 and vice versa), so taking the best of many checkpoints is not inflated.
OPD points are the rule-teacher students' top-3 split-sample results at teacher RL + OPD FLOPs. 4B panels = the OPD
teachers. Group-4 (smallest-rung) runs are excluded.

The board build embeds the panels in the page at @@PDATA@@ (section_html). Standalone, without building the page:

  cd rl-distill-scripts
  python -m analysis.run_board.pareto_r3 --plan-root <repo>/.scale_train_supervisors --cache-dir /dev/shm/run-board \
      [--panels-json FILE] [--snapshot-json FILE --note TEXT]

--panels-json writes the list embedded at @@PDATA@@; --snapshot-json adds the per-run tables (see README.md)."""
import json
from datetime import datetime, timezone
from pathlib import Path

from . import build as B, top5_r3

PARETO_EVD = 'qwen3-v2-tis-pareto-eval32-20261201'   # x32 evals of the RL rule checkpoints
OPD_EVD = 'qwen3-v2-tis-opdrule-eval32-20261202'     # top-3 x32 evals of the rule-teacher OPD students
SMALLRUNG = 'qwen3-v2-tis-smallrung-20261203'        # smallest group-16 rung: 4B mb16, 1.7B mb32
L = {'0p6b': '0.6B', '1p7b': '1.7B', '4b': '4B'}
RUNGS = {'4b': (16, 64, 256, 1024), '1p7b': (32, 128, 512, 2048)}   # fixed colour per rung
PANELS_JSON = None   # build_tis_r3 --pareto-json: section_html also writes the panels to this file


def _key(uri):
    return uri[5:].split('/', 1)[1].rsplit('/', 1)[0] + '/grades.json'


def _with_smallrung(rl, cache):
    out = dict(rl)
    for rid, r in B.load_sweep(cache, B.SUP / SMALLRUNG).items():
        v = dict(r['val']); v.pop(0, None)
        out[rid] = dict(id=rid, size=r['size'], band=r['band'], mb=r['mb'], curve=[[s, r['cum'][s], x] for s, x in sorted(v.items()) if s in r['cum']])
    return out


def results(rl, cache):
    """(size, band) -> list of evaluated rule checkpoints {run, optimal, mb, step, x (EF), val, a, b, full}; plus (done, total)
    counts. `rl` is cmp_r3.collect's RL record; the smallest group-16 rung is added here. Without plan-rule-*.json files the
    launched every-50-steps grid plans (plan-<size>-<group>.json) are used; grid points already evaluated in the r3 / r4
    top-5 evals (same protocol) are read from there."""
    rl = _with_smallrung(rl, cache)
    old = {}   # task name -> summary uri in the top-5 eval roots
    roots = set()
    for d in top5_r3.EVDS:
        for p in (B.SUP / d).glob('plan-b*.json'):
            pj = json.loads(p.read_text())
            if pj.get('launched_at'):
                roots.add(pj['eval_root'])
                for r in pj['runs']:
                    for c in r['candidates']:
                        old.setdefault(c['name'], c['summary_uri'])
    cands = {}
    rule_plans = sorted((B.SUP / PARETO_EVD).glob('plan-rule-*.json'))
    for p in rule_plans or (B.SUP / PARETO_EVD).glob('plan-*.json'):
        pj = json.loads(p.read_text())
        if pj.get('rule') or (pj.get('launched_at') and 'grid' in pj):
            roots.add(pj['eval_root'])
            for c in pj['candidates']:
                cands[(c['run_id'], c['step'])] = (c['summary_uri'] or old[c['name']], bool(c.get('optimal')))
                if pj.get('rule'):
                    roots.add('s3://' + c['summary_uri'][5:].split('/', 1)[0] + '/' + '/'.join(c['summary_uri'][5:].split('/')[1:4]))
    have = set().union(*(top5_r3._existing(r[5:].split('/', 1)[1] + '/') for r in roots)) if roots else set()
    out, done, total = {}, 0, 0
    for (rid, step), (uri, optimal) in cands.items():
        r = rl.get(rid)
        if not r or '-g4-' in rid:
            continue
        total += 1
        k = _key(uri)
        if k not in have:
            continue
        cum = {s: f for s, f, _ in r['curve']}
        if step not in cum:
            continue
        done += 1
        g = top5_r3._grades(k)
        out.setdefault((r['size'], r['band']), []).append(
            {'run': rid, 'optimal': optimal, 'mb': r['mb'], 'step': step, 'x': cum[step] / 1e18,
             'val': round(100 * dict((s, v) for s, _, v in r['curve'])[step], 2),
             'a': top5_r3._mean(g, 0, 16), 'b': top5_r3._mean(g, 16, 32), 'full': round(top5_r3._mean(g, 0, 32), 2)})
    return out, done, total


def frontier(pts):
    """Split-sample estimate at each evaluated budget, cheapest first: [[x, est, step_a, mb_a, step_b, mb_b]]."""
    s, out = sorted(pts, key=lambda p: p['x']), []
    for i, p in enumerate(s):
        c = s[:i + 1]
        fa, fb = max(c, key=lambda q: q['a']), max(c, key=lambda q: q['b'])
        out.append([round(p['x'], 4), round((fa['b'] + fb['a']) / 2, 2), fa['step'], fa['mb'], fb['step'], fb['mb']])
    return out


def opd_points(op):
    """(student size, band) -> the rule-teacher OPD students with a finished x32 eval: top-3 split-sample score `y` at
    x = teacher RL FLOPs to the teacher checkpoint (`tf`) + OPD FLOPs to the best-validation step, in EF. `op` is
    cmp_r3.collect's OPD record."""
    t5, _, _ = top5_r3.results([OPD_EVD])
    opd = {}
    for rid, t in t5.items():
        o = op.get(rid)
        if t['kind'] != 'opd' or not o:
            continue
        ofl = dict((s, f) for s, f, _ in o['curve']).get(t['bestval_step'])
        opd.setdefault((t['size'], t['band']), []).append(
            {'run': rid, 't': L[o['tsize']], 'tmb': o['tmb'], 'tstep': o['tbest_step'], 'x4': o['x4'], 'y': t['split'], 'n': t['n'], 'nt': t['n_total'],
             'x': ((o['teacher_flops'] or 0) + (ofl or 0)) / 1e18, 'tf': (o['teacher_flops'] or 0) / 1e18})
    return opd


def panels(pts, opd):
    """The panel list embedded in the page at @@PDATA@@ (one panel per size x band with points) and the 4B teacher rows."""
    from . import cmp_r3
    out, rows = [], []
    for size in ('1p7b', '4b'):
        for band in cmp_r3.BN:
            P = pts.get((size, band), [])
            if not P:
                continue
            for p in P:
                p['rank'] = RUNGS[size].index(p['mb'])
            out.append({'title': f'{L[size]} {"student" if size == "1p7b" else "teacher"} · {cmp_r3.BN[band]}', 'size': size,
                        'pts': [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in p.items() if k not in ('run', 'optimal', 'a', 'b')} for p in P],
                        'front': frontier(P),
                        'opd': [{k: v for k, v in o.items() if k != 'run'} for o in opd.get((size, band), [])] if size == '1p7b' else []})
            if size == '4b':   # OPD teachers = the rule checkpoints of each 4B run (all evaluated points here are rule checkpoints)
                cand = sorted(P, key=lambda q: (q['mb'], q['step']))
                rows.append(f'<tr><td>{cmp_r3.BN[band]}</td><td>' + ', '.join(
                    f'mb {p["mb"]:,} @{p["step"]} <span class="cmp-sub">{p["x"]:.2f} EF · {p["full"]:.1f}</span>' for p in cand) + '</td></tr>')
    return out, rows


def section_html(rl, op, cache):
    pts, done, total = results(rl, cache)
    P, rows = panels(pts, opd_points(op))
    if PANELS_JSON:
        Path(PANELS_JSON).write_text(json.dumps(P, separators=(',', ':')))
    tpl = (B.TEMPLATES / 'pareto_r3_tpl.html').read_text()
    return (tpl.replace('@@PDATA@@', json.dumps(P, separators=(',', ':'))).replace('@@PDONE@@', str(done))
            .replace('@@PTOTAL@@', str(total)).replace('@@PROWS@@', ''.join(rows) or '<tr><td colspan="2">no 4B x32 results yet</td></tr>'))


def _prompt_batch(rid):
    """Prompts per training step of an RL run, from its run record."""
    from . import build_tis_r3
    for plan_dir in (build_tis_r3.R3, build_tis_r3.R4, SMALLRUNG):
        record = B.SUP / plan_dir / 'runs' / rid / 'run.json'
        if record.exists():
            return json.loads(record.read_text())['prompt_batch']
    raise KeyError(rid)


def run_tables(pts, opd, op):
    """Per-run tables for the snapshot. RL: one row per run with its evaluated rule checkpoints (step, cumulative FLOPs in EF,
    validation mean@16, x32 over all 32 samples and over each half) and the 2-fold split-sample x32 over them. OPD: one row
    per student with its teacher checkpoint, split-sample x32 and FLOPs."""
    from . import cmp_r3
    runs = {}
    for (size, band), P in pts.items():
        for p in P:
            run = runs.setdefault(p['run'], dict(run=p['run'], model=f'Qwen3-{L[size]}-Base', band=band, band_name=cmp_r3.BN[band],
                                                 mb=p['mb'], prompts_per_step=_prompt_batch(p['run']), checkpoints=[], _pts=[]))
            run['_pts'].append(p)
            run['checkpoints'].append(dict(step=p['step'], ef=p['x'], val=p['val'], x32=p['full'], x32_a=round(p['a'], 4),
                                           x32_b=round(p['b'], 4), optimal=p['optimal']))
    for run in runs.values():
        run['split_x32'] = frontier(run.pop('_pts'))[-1][1]
        run['checkpoints'].sort(key=lambda c: c['step'])
    opd_rows = [dict(run=o['run'], student_model=f'Qwen3-{L[size]}-Base', band=band, band_name=cmp_r3.BN[band], teacher_run=op[o['run']]['teacher'],
                     teacher_mb=o['tmb'], teacher_step=o['tstep'], x4=o['x4'], split_x32=o['y'], evals_done=o['n'], evals_total=o['nt'],
                     teacher_ef=o['tf'], total_ef=o['x'])
                for (size, band), O in opd.items() for o in O]
    return (sorted(runs.values(), key=lambda r: (r['model'], list(cmp_r3.BN).index(r['band']), r['mb'])),
            sorted(opd_rows, key=lambda r: (list(cmp_r3.BN).index(r['band']), r['teacher_mb'], r['teacher_step'], r['run'])))


def snapshot_text(snap):
    """JSON text of a snapshot with one panel / run / OPD student per line, so the tables read and diff by row."""
    def value(v):
        return '[\n' + ',\n'.join('  ' + json.dumps(x) for x in v) + '\n ]' if isinstance(v, list) else json.dumps(v)
    return '{\n' + ',\n'.join(f' {json.dumps(k)}: {value(v)}' for k, v in snap.items()) + '\n}\n'


def main():
    ap = B.arg_parser(__doc__, page=False)
    ap.add_argument('--panels-json', help='write the panels (the list embedded in the page at @@PDATA@@)')
    ap.add_argument('--snapshot-json', help='write the panels plus the per-run RL and OPD tables')
    ap.add_argument('--note', default='', help='text stored in the snapshot, e.g. which runs were still training')
    a = ap.parse_args()
    from . import build_tis_r3, cmp_r3
    build_tis_r3.configure(a.plan_root, a.cache_dir)
    cache = json.loads(B.CACHE.read_text()) if B.CACHE.exists() else {}
    rl, op = cmp_r3.collect(B, cache)
    pts, done, total = results(rl, cache)
    opd = opd_points(op)
    B.CACHE.write_text(json.dumps(cache))
    P, _ = panels(pts, opd)
    if a.panels_json:
        Path(a.panels_json).write_text(json.dumps(P, separators=(',', ':')))
    if a.snapshot_json:
        runs, opd_runs = run_tables(pts, opd, op)
        snap = dict(note=a.note, built_at=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), rule_evals_done=done,
                    rule_evals_total=total, panels=P, runs=runs, opd_runs=opd_runs)
        Path(a.snapshot_json).write_text(snapshot_text(snap))
    print(f'{done}/{total} rule evals done, {len(P)} panels, {sum(len(p["opd"]) for p in P)} OPD students')


if __name__ == '__main__':
    main()
