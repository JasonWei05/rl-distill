"""RL vs OPD at matched essential FLOPs for the TIS r3 board: summary table, score-vs-FLOPs panels and the per-pair ledger.
collect(B, cache) returns the per-run RL and OPD records (validation curves at cumulative FLOPs) that every section and
pareto_r3 use; B is the configured build module. section_html(B, cache) returns a self-contained HTML block (classes
prefixed cmp-) that build_tis_r3.py inserts at <!--CMP-->.
FLOPs: B.cum_flops for RL, teacher RL FLOPs to its best step + B.opd_cum_flops for OPD (see build.py)."""
import html, json

L = {'0p6b': '0.6B', '1p7b': '1.7B', '4b': '4B'}
BN = {'easy': 'Easy', 'hard': 'Medium', 'very_hard': 'Hard', 'extreme': 'Extreme'}   # display names, 4-band v2 layout
PARETO = False   # build_tis_r3 sets True: Pareto section on the checkpoint rule after the top-5 block (pareto_r3.py)


def _ef(x):
    return '—' if x is None else (f'{x / 1e18:.2f}' if x >= 1e17 else f'{x / 1e18:.3f}')


def _done(s):
    return s.startswith('COMPLETED')


def _rl_at(rs, budget):
    best = None
    for r in rs:
        for s, f, x in r['curve']:
            if f <= budget and (best is None or x > best[0]):
                best = (x, r['mb'], s)
    return best


def _delta(a, b):
    if a is None or b is None:
        return '<td class="num">—</td>'
    d = (a - b) * 100
    cls = 'cmp-pos' if d > 0.25 else ('cmp-neg' if d < -0.25 else 'cmp-tie')
    return f'<td class="num {cls}">{d:+.1f}</td>'


_SEEDS = {}
def _seed_runs(B, cache):
    # extreme small-batch seed reruns (seeds 43 / 44): teacher curves / cumulative FLOPs for the OPD runs distilled from them
    if not _SEEDS:
        _SEEDS.update(B.load_sweep(cache, B.SUP / 'qwen3-v2-tis-r4-extreme-seeds-20261201'))
    return _SEEDS


def collect(B, cache):
    sw, op = B.sweep_runs(cache), B.opd_runs(cache)
    rl = {}
    for r in sw.values():
        v = dict(r['val']); v.pop(0, None)
        if not v:
            continue
        bs = max(v, key=v.get)
        rl[r['id']] = dict(id=r['id'], size=r['size'], band=r['band'], mb=r['mb'], status=r['status'], best=v[bs], best_step=bs,
                           flops_best=r['cum'].get(bs), curve=[[s, r['cum'][s], x] for s, x in sorted(v.items()) if s in r['cum']])
    od = {}
    for r in op.values():
        v = dict(r['val']); v.pop(0, None)
        if not v:
            continue
        # a substituted teacher (build_tis_r3.G4_SUBST: seed-43 rerun shown in the seed-42 g4 cell) is keyed by the seed-42 id
        t = sw.get(r['teacher']) or next((x for x in sw.values() if x.get('shown_id') == r['teacher']), None)
        if t is None and r['teacher'] in _seed_runs(B, cache):   # seed-43 / 44 extreme reruns as OPD teachers
            t = _seed_runs(B, cache)[r['teacher']]
        last, bs = max(v), max(v, key=v.get)
        oc = B.opd_cum_flops(r['ssize'], r['tsize'], r['rows'], max(last, 1)) if r['rows'] else {}
        od[r['id']] = dict(student=r['ssize'], teacher=r['teacher'], tsize=r['tsize'], tmb=r['tmb'], band=r['band'], tbest=r['tbest'], tbest_step=r['tbest_step'],
                           status=r['status'], best=v[bs], best_step=bs, last=last, teacher_flops=t['cum'].get(r['tbest_step']) if t else None,
                           opd_flops_best=oc.get(bs), x4='x4-' in r['id'], curve=[[s, oc[s], x] for s, x in sorted(v.items()) if s in oc])
    return rl, od


def section_html(B, cache):
    rl, op = collect(B, cache)
    groups = {}
    for o in op.values():
        groups.setdefault((o['student'], o['band']), []).append(o)
    keys = sorted(groups, key=lambda g: (['0p6b', '1p7b'].index(g[0]), list(BN).index(g[1])))
    summ, rows, panels = [], [], []
    for ss, b in keys:
        rs = sorted([r for r in rl.values() if r['size'] == ss and r['band'] == b], key=lambda r: r['mb'])
        rbest = max(rs, key=lambda r: r['best']) if rs else None
        items = sorted(groups[(ss, b)], key=lambda o: (o['tsize'], o['tmb'], o['x4']))
        top = None
        for i, o in enumerate(items):
            tot = (o['teacher_flops'] or 0) + (o['opd_flops_best'] or 0)
            m = _rl_at(rs, tot)
            short = o['last'] < 100 and not _done(o['status'])
            if not short and (top is None or o['best'] > top[0]['best']):
                top = (o, tot, m)
            st = 'done' if _done(o['status']) else ('running' if o['status'] == 'IN_PROGRESS' else html.escape(o['status'].lower()))
            mcell = (f'<td class="num">{m[0] * 100:.1f}<span class="cmp-sub"> mb {m[1]:,}</span></td>' + _delta(o['best'], m[0])) if m \
                else '<td class="num">—</td><td class="num">—</td>'
            rows.append(f'<tr class="{"cmp-grp" if i == 0 else ""}{" cmp-dim" if short else ""}"><td>{L[ss]} · {BN[b]}</td>'
                        f'<td>{L[o["tsize"]]} mb {o["tmb"]:,} <span class="cmp-sub">{o["tbest"] * 100:.1f} @{o["tbest_step"]}</span></td>'
                        f'<td>{"4×" if o["x4"] else "1×"}</td><td class="num"><b>{o["best"] * 100:.1f}</b></td>'
                        f'<td class="num">{o["best_step"]}<span class="cmp-sub">/{o["last"]}</span></td>'
                        f'<td class="num">{_ef(o["teacher_flops"])}</td><td class="num">{_ef(o["opd_flops_best"])}</td><td class="num">{_ef(tot)}</td>'
                        f'{_delta(o["best"], rbest["best"] if rbest else None)}{mcell}<td>{st}</td></tr>')
        if top and rbest:
            o, tot, m = top
            summ.append(f'<tr><td>{L[ss]} · {BN[b]}</td><td class="num"><b>{rbest["best"] * 100:.1f}</b><span class="cmp-sub"> mb {rbest["mb"]:,}'
                        f'{"" if _done(rbest["status"]) else " · running"}</span></td><td class="num">{_ef(rbest["flops_best"])}</td>'
                        f'<td class="num"><b>{o["best"] * 100:.1f}</b><span class="cmp-sub"> {L[o["tsize"]]} mb {o["tmb"]:,}{" · 4×" if o["x4"] else ""}</span></td>'
                        f'<td class="num">{_ef(o["teacher_flops"])} + {_ef(o["opd_flops_best"])}</td>{_delta(o["best"], rbest["best"])}'
                        f'<td class="num">{m[0] * 100:.1f}</td>{_delta(o["best"], m[0])}</tr>')
        rlser = []
        g16 = [r for r in rs if not r['id'].endswith('-g4-s42')]
        for r in rs:
            i = 3 if r['id'].endswith('-g4-s42') else g16.index(r)
            pts, mx = [], -1
            for s, f, x in r['curve']:
                mx = max(mx, x)
                pts.append([round(f / 1e18, 4), round(mx * 100, 2), s, round(x * 100, 2)])
            rlser.append({'mb': r['mb'], 'rank': i, 'g4': i == 3, 'done': _done(r['status']), 'pts': pts})
        ops = []
        for o in groups[(ss, b)]:
            tf = o['teacher_flops'] or 0
            pm, mx = [], -1
            for s, f, x in o['curve']:
                mx = max(mx, x)
                pm.append([round((tf + f) / 1e18, 4), round(mx * 100, 2), s, round(x * 100, 2)])
            ops.append({'t': L[o['tsize']], 'tmb': o['tmb'], 'x4': o['x4'], 'tf': round(tf / 1e18, 3), 'of': round((o['opd_flops_best'] or 0) / 1e18, 3),
                        'best': round(o['best'] * 100, 2), 'step': o['best_step'], 'last': o['last'], 'done': _done(o['status']),
                        'tb': round(o['tbest'] * 100, 1), 'tstep': o['tbest_step'], 'pts': pm})
        panels.append({'title': f'{L[ss]} student · {BN[b]}', 'rl': rlser, 'opd': ops})
    tpl = (B.TEMPLATES / 'cmp_r3_tpl.html').read_text()
    try:
        t5 = top5_html(B, rl, op)
    except Exception as e:  # the board must still build if S3 is unreachable
        t5 = f'<p class="note">Top-5 re-evaluation results unavailable this refresh ({html.escape(type(e).__name__)}).</p>'
    if PARETO:
        from . import pareto_r3
        try:
            t5 += pareto_r3.section_html(rl, op, cache)
        except Exception as e:  # the board must still build if S3 is unreachable
            t5 += f'<p class="note">All-checkpoint Pareto section unavailable this refresh ({html.escape(type(e).__name__)}: {html.escape(str(e))[:200]}).</p>'
    return (tpl.replace('@@SUMMARY@@', ''.join(summ)).replace('@@ROWS@@', ''.join(rows))
            .replace('@@DATA@@', json.dumps(panels, separators=(',', ':'))).replace('@@TOP5@@', t5))


def top5_html(B, rl, op):
    """Section block: top-5 checkpoint x32 re-evaluation (split-sample) vs training FLOPs, per student and band."""
    from . import top5_r3
    res, n_done, n_tasks = top5_r3.results()
    if not n_tasks:
        return ''
    cells = {}
    for rid, t in res.items():
        if t['kind'] == 'rl':
            r = rl.get(rid)
            if not r:
                continue
            fl = dict((s, f) for s, f, _ in r['curve']).get(t['bestval_step'])
            g4 = rid.endswith('-g4-s42')
            pt = {'k': 'rl', 'id': rid, 'mb': r['mb'], 'g4': g4, 'x': (fl or 0) / 1e18}
        else:
            o = op.get(rid)
            if not o:
                continue
            ofl = dict((s, f) for s, f, _ in o['curve']).get(t['bestval_step'])
            pt = {'k': 'opd', 'id': rid, 't': L[o['tsize']], 'tmb': o['tmb'], 'x4': o['x4'],
                  'x': ((o['teacher_flops'] or 0) + (ofl or 0)) / 1e18, 'tf': (o['teacher_flops'] or 0) / 1e18}
        pt.update(tr=t.get('training'), y=t['split'], mx=t['max'], bv=t['bestval_val'], bvx=t['bestval_x32'], n=t['n'], nt=t['n_total'])
        cells.setdefault((t['size'], t['band']), []).append(pt)
    for rid, r in rl.items():   # still-training RL runs with no x32 result yet: open dot at best validation
        if rid in res or r['size'] not in ('0p6b', '1p7b') or _done(r['status']) or (r['size'], r['band']) not in cells:
            continue
        cells[(r['size'], r['band'])].append({'k': 'rl', 'id': rid, 'mb': r['mb'], 'g4': rid.endswith('-g4-s42'), 'x': (r['flops_best'] or 0) / 1e18,
                                              'vo': 1, 'tr': max(s for s, _, _ in r['curve']), 'y': r['best'] * 100, 'mx': r['best'] * 100,
                                              'bv': r['best'] * 100, 'bvx': r['best'] * 100, 'bs': r['best_step'], 'n': 0, 'nt': 5})
    rows, panels = [], []
    for key in sorted(cells, key=lambda g: (['0p6b', '1p7b'].index(g[0]), list(BN).index(g[1]))):
        pts = cells[key]
        rls = sorted([p for p in pts if p['k'] == 'rl' and not p.get('vo')], key=lambda p: p['mb'])
        mbs = sorted({p['mb'] for p in rls if not p['g4']})
        mbs = sorted(set(mbs) | {p['mb'] for p in pts if p.get('vo') and not p['g4']})
        for p in pts:
            if p['k'] == 'rl':
                p['rank'] = 3 if p['g4'] else mbs.index(p['mb'])
        ops = [p for p in pts if p['k'] == 'opd']
        br = max(rls, key=lambda p: p['y']) if rls else None
        bo = max(ops, key=lambda p: p['y']) if ops else None
        adv = None
        for p in ops:
            prior = [q['y'] for q in rls if q['x'] <= p['x']]
            if prior:
                d = p['y'] - max(prior)
                if adv is None or d > adv[0]:
                    adv = (d, p)
        f = lambda v: f'{v:.1f}'
        cellname = f'{L[key[0]]} · {BN[key[1]]}'
        rows.append(f'<tr><td>{cellname}</td>'
                    f'<td class="num">{f(br["y"]) if br else "—"}<span class="cmp-sub"> {"mb " + format(br["mb"], ",") + (" g4" if br["g4"] else "") if br else ""}</span></td>'
                    f'<td class="num">{f(bo["y"]) if bo else "—"}<span class="cmp-sub"> {(bo["t"] + " mb " + format(bo["tmb"], ",") + (" 4×" if bo["x4"] else "")) if bo else ""}</span></td>'
                    + (_delta(bo['y'] / 100, br['y'] / 100) if (br and bo) else '<td class="num">—</td>')
                    + (f'<td class="num">{adv[1]["x"]:.2f}</td>' + _delta(adv[0] / 100, 0) if adv else '<td class="num">—</td><td class="num">—</td>')
                    + f'<td class="num">{sum(p["n"] for p in pts if not p.get("vo"))}/{sum(p["nt"] for p in pts if not p.get("vo"))}</td></tr>')
        panels.append({'title': cellname, 'pts': pts})
    tpl = (B.TEMPLATES / 'cmp_r3_top5_tpl.html').read_text()
    return (tpl.replace('@@T5ROWS@@', ''.join(rows)).replace('@@T5DATA@@', json.dumps(panels, separators=(',', ':')))
            .replace('@@T5DONE@@', str(n_done)).replace('@@T5TOTAL@@', str(n_tasks)))
