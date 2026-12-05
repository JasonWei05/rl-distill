#!/usr/bin/env python3
"""Build the rl-distill run board (one HTML page) from supervisor state and pod logs in the plan dirs.

Sections: v2 batch sweep (status grid, learning curves vs step / responses / essential FLOPs), OPD-64 distillation
runs (table + curves), finished runs, watch list. The plan dirs are read only; the only files written are the page and
the two parse caches in --cache-dir. This module is the renderer and the base board (IcePop r2); build_tis_r3.py and
build_tis_r5.py point it at the TIS plan dirs.

  cd rl-distill-scripts
  python -m analysis.run_board.build OUT_HTML --plan-root <repo>/.scale_train_supervisors --cache-dir /dev/shm/run-board

FLOPs follow the essential-FLOP convention of analysis/qwen3_flops_matched_opd_vs_rl.py (docs/QWEN3_RESULTS.md section 7):
per forward 2*N_blk per prompt token, 2*N per response token (N = N_blk + hidden * vocab, the LM head on response positions
only) and 2*A*S^2 for the attention scores over S tokens. An RL step is generation (prompt prefill once per group, decode per
response) plus 3 forwards for the responses of mixed-reward groups only; an OPD step is 4 student forwards plus 1 teacher
forward per response. The old-log-prob recompute, padding, validation and checkpointing are not counted.
`fwd` is imported from that script and `consts` is its `model_consts` with the four Qwen3 configs written out. The per-step
sums differ in their inputs, so both are kept: that script uses per-sample lengths from the W&B trace tables, split by
correctness, with 64 groups of 16; `cum_flops` / `opd_cum_flops` here use the mean prompt and response length and the group and
response counts of each step's pod-log metrics line. The attention term is therefore evaluated at the mean length (the length
variance is dropped) and trained responses are given the batch-mean length. The two agree when every response in a step has
the same lengths (tests/special_standalone/test_rl_distill_run_board_flops.py).
"""
import argparse, json, os, re
from datetime import datetime, timezone
from pathlib import Path

from ..qwen3_flops_matched_opd_vs_rl import fwd

# paths, set by configure(): plan-dir root, the board's RL sweep / OPD plan dirs, the x32 eval index, the page templates
# (templates/ next to this file) and the caches
SUP = SWEEP = OPD = EVALS = TEMPLATES = CACHE_DIR = CACHE = NLL_CACHE = None
# overridable for other boards (build_tis_r3.py, build_tis_r5.py): run-id infix, OPD plan file, page template, show unfinished
# runs as stopped
INFIX = 'v2ip'
OPD_PLAN = 'opd_plan.json'
TEMPLATE = 'board_tpl.html'
STOP_UNFINISHED = False
PATIENCE = 15   # early-stop patience (validations) shown in the sweep cells / watch cards; r5 board sets 30
COUNT_ABLATION_JOBS = True   # count the live ablation runs in the summary strip
SCATTER_SPLIT = True   # scatter shows only runs with the near-best x32 re-evaluation (split-sample y)


def configure(plan_root, cache_dir, template_dir=None):
    """Set the plan-dir root (the .scale_train_supervisors directory, read only), the local directory for parse_cache.json,
    nll_cache.json and the S3 grade cache, and the page-template directory (default: templates/ next to this file)."""
    global SUP, SWEEP, OPD, EVALS, TEMPLATES, CACHE_DIR, CACHE, NLL_CACHE
    SUP = Path(plan_root).resolve()
    SWEEP = OPD = SUP / 'qwen3-v2-icepop-20261109'          # r2: IcePop RL reruns (runs/), OPD in opd-runs/ + opd_plan.json
    EVALS = SUP / 'qwen3-v2-icepop-eval32-20261109' / 'evals.json'
    TEMPLATES = Path(template_dir).resolve() if template_dir else Path(__file__).resolve().parent / 'templates'
    CACHE_DIR = Path(cache_dir)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    CACHE, NLL_CACHE = CACHE_DIR / 'parse_cache.json', CACHE_DIR / 'nll_cache.json'


SIZES = [('0p6b', '0.6B', [256, 1024, 4096]), ('1p7b', '1.7B', [128, 512, 2048]), ('4b', '4B', [64, 256, 1024])]
OPD_PAIRS = (('4b', '1p7b'), ('4b', '0p6b'), ('1p7b', '0p6b'))   # (teacher, student) OPD panel rows; r5 board: 4B -> 1.7B only
SCATTER_STUDENTS = ('0p6b', '1p7b')
NEW_RUNG = {}   # {size: mb} of an extra smallest rung at group size 4 (r3 board); drawn in color slot 6 (7 = its 4x-OPD dashed)


def group_of(rid):
    return int(re.search(r'-g(\d+)-s\d+$', rid).group(1))


def slot_of(size, mb):
    return 6 if NEW_RUNG.get(size) == mb else [m for m in dict((k, x) for k, _, x in SIZES)[size] if m != NEW_RUNG.get(size)].index(mb)


def legend_of(size, suffix=''):
    return [{'label': f'mb {m:,}' + (' · group 4' if NEW_RUNG.get(size) == m else '') + suffix,
             'slot': slot_of(size, m) + ((1 if NEW_RUNG.get(size) == m else 3) if suffix else 0)} for m in dict((k, x) for k, _, x in SIZES)[size]]
BANDS = [('easy', 'Easy', '6–8/8'), ('medium', 'Medium', '4–5/8'), ('hard', 'Hard', '2–3/8'), ('very_hard', 'Very hard', '1/8')]
SHOWN_BANDS = {b for b, *_ in BANDS}
# Qwen3-{0.6B,1.7B,4B,8B}-Base config: hidden, layers, intermediate, query heads, key-value heads, head dim (vocab 151936)
CFG = {'0p6b': (1024, 28, 3072, 16, 8, 128), '1p7b': (2048, 28, 6144, 16, 8, 128), '4b': (2560, 36, 9728, 32, 8, 128),
       '8b': (4096, 36, 12288, 32, 8, 128)}
FLOP_KEYS = ['response_length/mean', 'prompt_length/mean', 'train/reward_group/total/count',
             'train/reward_group/mixed/count', 'train/num_responses_all_generated']
STEP_RE = re.compile(r'step:(\d+) - ')
VAL_RE = re.compile(r'val-core/math/acc/mean@(\d+):(?:np\.float64\()?([\d.]+)')
INIT_RE = re.compile(r"[Ii]nitial validation metrics.*?'val-core/math/acc/mean@(\d+)': (?:np\.float64\()?([\d.]+)")
ES_RE = re.compile(r'EARLY_STOPPING_STATE_SAVED step=(\d+) best=([\d.]+) best_step=(\d+) misses=(\d+)')


def parse_log(path, cache):
    """Return {val: {step: v}, rows: {step: {flop keys}}, es: [step,best,best_step,misses]|None, done: rc|None}."""
    st = path.stat()
    key = str(path)
    hit = cache.get(key)
    if hit and hit['size'] == st.st_size:
        return hit['data']
    val, rows, es, done = {}, {}, None, None
    with open(path, errors='ignore') as f:
        for line in f:
            if 'mean@' in line:
                m = STEP_RE.search(line)
                v = VAL_RE.search(line)
                if m and v:
                    val[int(m.group(1))] = float(v.group(2))
                else:
                    i = INIT_RE.search(line)
                    if i:
                        val.setdefault(0, float(i.group(2)))
            if 'response_length/mean:' in line:
                m = STEP_RE.search(line)
                if m:
                    row = {}
                    for k in FLOP_KEYS:
                        x = re.search(re.escape(' ' + k) + r':(?:np\.\w+\()?([\d.]+)', line)
                        if x:
                            row[k] = float(x.group(1))
                    if len(row) == len(FLOP_KEYS):
                        rows[int(m.group(1))] = row
            if 'EARLY_STOPPING_STATE_SAVED' in line:
                e = ES_RE.search(line)
                if e:
                    es = [int(e.group(1)), float(e.group(2)), int(e.group(3)), int(e.group(4))]
            if 'RUN_DONE rc=' in line:
                done = int(re.search(r'RUN_DONE rc=(\d+)', line).group(1))
    data = {'val': val, 'rows': rows, 'es': es, 'done': done}
    cache[key] = {'size': st.st_size, 'data': data}
    return data


def run_logs(d, cache):
    val, rows, es = {}, {}, None
    for p in sorted(Path(d, 'pod-logs').glob('*.log'), key=os.path.getmtime):
        x = parse_log(p, cache)
        val.update({int(k): v for k, v in x['val'].items()})
        rows.update({int(k): v for k, v in x['rows'].items()})
        if x['es']:
            es = x['es']
    return val, rows, es


def consts(k):
    """N (linear parameters incl. the LM head), Nb (blocks only) and A (layers * query heads * head dim) of a Qwen3 size."""
    h, L, I, nq, nkv, dh = CFG[k]
    nb = L * (2 * h * nq * dh + 2 * h * nkv * dh + 3 * h * I)
    return dict(N=nb + h * 151936, Nb=nb, A=L * nq * dh)


def cum_flops(size, rows, last, g=16):
    """{step: cumulative essential RL FLOPs} for steps 1..last at group size g; a step without a metrics row uses the
    nearest logged step's row."""
    if not rows:
        return {}
    m = consts(size)
    steps = sorted(rows)

    def f(r):
        p, res, G, T = (r['prompt_length/mean'], r['response_length/mean'], r['train/reward_group/total/count'],
                        r['train/num_responses_all_generated'])
        gen = G * (2 * m['Nb'] * p + 2 * m['A'] * p * p) + T * (2 * m['N'] * res + 2 * m['A'] * ((p + res) ** 2 - p * p))
        return gen + g * r['train/reward_group/mixed/count'] * 3 * fwd(m, p, res)
    out, c = {}, 0.0
    for s in range(1, last + 1):
        c += f(rows[s] if s in rows else rows[min(steps, key=lambda x: abs(x - s))])
        out[s] = c
    return out


def opd_cum_flops(ssize, tsize, rows, last):
    """{step: cumulative essential OPD FLOPs} (qwen3_flops_matched_opd_vs_rl.opd_step at the step's mean lengths): per
    response student generation + teacher scoring + student training = 4 student forwards + 1 teacher forward over prompt +
    response."""
    if not rows:
        return {}
    s, t = consts(ssize), consts(tsize)
    steps = sorted(rows)
    out, c = {}, 0.0
    for st in range(1, last + 1):
        r = rows[st] if st in rows else rows[min(steps, key=lambda x: abs(x - st))]
        p, res, T = r['prompt_length/mean'], r['response_length/mean'], r['train/num_responses_all_generated']
        c += T * (4 * fwd(s, p, res) + fwd(t, p, res))
        out[st] = c
    return out


def state(d):
    try:
        return json.loads(Path(d, 'state.json').read_text())
    except Exception:
        return {'status': 'NOT_SUBMITTED'}


def load_sweep(cache, sweep=None):
    """RL runs of one plan dir (default SWEEP): status, validation curve and cumulative FLOPs per run id."""
    out = {}
    for d in sorted(((sweep or SWEEP) / 'runs').iterdir()):
        if not d.name.startswith('q3-') or not (d / 'run.json').exists():   # runs/ also holds archived attempts under other names
            continue
        run = json.loads((d / 'run.json').read_text())
        if run['difficulty'] not in SHOWN_BANDS:
            continue
        try:
            li = json.loads((d / 'launch_intent.json').read_text())
        except Exception:
            li = {}
        val, rows, es = run_logs(d, cache)
        st = state(d)
        if STOP_UNFINISHED and not st['status'].startswith('COMPLETED'):
            st = dict(st, status='MANUALLY_STOPPED')
        last = max(val) if val else 0
        fl = cum_flops(d.name.split('-')[1], rows, last, group_of(d.name))
        out[d.name] = dict(
            id=d.name, size=d.name.split('-')[1], band=run['difficulty'], mb=run['optimizer_response_batch'], g=group_of(d.name),
            status=st['status'], job=st.get('job_id'), gpus=li.get('gpus', run['gpus']), wandb=run.get('wandb_url'),
            borrow=li.get('allow_borrowing', run['allow_borrowing']),
            es=es, val=sorted(val.items()), flops=[[s, fl[s], v] for s, v in sorted(val.items()) if s in fl], cum=fl,
            step=max([last] + list(rows)) if (val or rows) else 0)
    return out


ABL = [('tis', 'TIS + PPO clip (r1)', 'q3-4b-v2-{b}-mb256-g16-s42', 'qwen3-v2-batch-sweep-20261108'),
       ('ip', 'IcePop [0.5, 5.0]', 'q3-4b-v2ip-{b}-mb256-g16-s42', 'qwen3-v2-icepop-20261109'),
       ('live', 'IcePop [0.8, 3.0]', 'q3-4b-v2ip0830-{b}-mb256-g16-s42', 'qwen3-v2-icepop-lo08-20261110')]


NLL_RE = re.compile(r'rollout_corr/rollout_log_ppl:(?:np\.float64\()?([\d.e+-]+)')


def nll_series(d, cache):
    """Per-step sampled-token NLL (vLLM rollout log-probs; an entropy estimate) from a run's pod logs."""
    out = {}
    for p in sorted(Path(d, 'pod-logs').glob('*.log'), key=os.path.getmtime):
        key, size = str(p), p.stat().st_size
        hit = cache.get(key)
        if not (hit and hit['size'] == size):
            vals = {}
            with open(p, errors='ignore') as f:
                for line in f:
                    if 'rollout_log_ppl' in line:
                        m, e = STEP_RE.search(line), NLL_RE.search(line)
                        if m and e:
                            vals[int(m.group(1))] = float(e.group(1))
            hit = cache[key] = {'size': size, 'data': vals}
        out.update({int(k): v for k, v in hit['data'].items()})
    return out


def smooth(series, w=10, every=5):
    """Trailing w-step mean, sampled every `every` steps."""
    steps = sorted(series)
    out = []
    for s in steps:
        if s % every == 0:
            xs = [series[t] for t in range(s - w + 1, s + 1) if t in series]
            out.append((s, sum(xs) / len(xs)))
    return out


def ablation_runs(cache):
    """4B mb256 objective comparison: the r1 TIS runs and the IcePop [0.8, 3.0] runs (the [0.5, 5.0] runs are in the sweep)."""
    global SWEEP, STOP_UNFINISHED
    out, saved = {}, (SWEEP, STOP_UNFINISHED)
    try:
        for fam, _, pat, sub in ABL:
            SWEEP, STOP_UNFINISHED = SUP / sub, fam == 'tis'   # the r1 TIS runs all finished or were stopped on 11-09
            for k, r in sweep_runs(cache).items():
                if r['size'] == '4b' and r['mb'] == 256:
                    out[k] = dict(r, family=fam)
    finally:
        SWEEP, STOP_UNFINISHED = saved
    return out


def load_opd(cache, opd=None, plan=None):
    """OPD runs listed in one plan file (default OPD / OPD_PLAN): status, validation curve and per-step metric rows."""
    opd = opd or OPD
    if not (opd / (plan or OPD_PLAN)).exists():
        return {}
    plan = json.loads((opd / (plan or OPD_PLAN)).read_text())
    out = {}
    for r in plan['runs']:
        if r['difficulty'] not in SHOWN_BANDS:
            continue
        d = Path(r['run_dir']) if r.get('run_dir') else opd / 'runs' / r['id']
        val, rows, es = run_logs(d, cache) if d.exists() else ({}, {}, None)
        st = state(d)
        if STOP_UNFINISHED and not st['status'].startswith('COMPLETED'):
            st = dict(st, status='MANUALLY_STOPPED')
        out[r['id']] = dict(id=r['id'], teacher=r['teacher_run'], tsize=r['teacher_run'].split('-')[1],
                            tmb=int(r['teacher_run'].split('-mb')[1].split('-')[0]), band=r['difficulty'],
                            ssize={'Qwen/Qwen3-0.6B-Base': '0p6b', 'Qwen/Qwen3-1.7B-Base': '1p7b'}[r['student']],
                            tbest=r.get('teacher_best_score', 0.0), tbest_step=r.get('teacher_best_step', 0), gpus=r['gpus'], borrow=True,
                            status=st['status'], job=st.get('job_id'), es=es, val=sorted(val.items()),
                            step=max([0] + list(rows) + list(val)), wandb=r.get('wandb_url'), rows=rows)
    return out


# the board's run sets; build_tis_r3.py / build_tis_r5.py replace these with merged views of several plan dirs
sweep_runs, opd_runs = load_sweep, load_opd


def label(size):
    return {'0p6b': '0.6B', '1p7b': '1.7B', '4b': '4B'}[size]


def done(st): return st.startswith('COMPLETED')


def pill(st, es=None, patience=15):
    if done(st): return '<span class="pill done">done</span>'
    if st == 'IN_PROGRESS':
        if es and es[3] >= patience * 2 // 3: return '<span class="pill watch">running · near stop</span>'
        return '<span class="pill run">running</span>'
    if st == 'QUEUED': return '<span class="pill queued">queued</span>'
    if st == 'MANUALLY_STOPPED': return '<span class="pill queued">stopped</span>'
    return f'<span class="pill bad">{st.lower()}</span>'


def wb(url, text='W&amp;B'):
    return f'<a class="wb" href="{url}" target="_blank" rel="noopener" title="Open this run in W&amp;B">{text}&#8599;</a>' if url else ''


def sweep_cell(r):
    if not r['es']:
        return f'<td class="c q"><div class="meta">{r["status"].lower()}</div><div class="tag">{wb(r.get("wandb"))}</div></td>'
    step, best, bstep, miss = r['es'][0], r['es'][1] * 100, r['es'][2], r['es'][3]
    cur = max(step, r['step'])
    if r['status'] == 'MANUALLY_STOPPED':
        cls, tag = 'q', 'stopped (not resumed)'
    elif done(r['status']):
        cls, tag = 'done', f'hit {cur}' if cur in (1000, 2000) else 'early-stopped'   # continued runs have a 2000 cap
    else:
        cls, tag = ('watch' if miss >= PATIENCE * 2 // 3 else 'run'), f'{miss}/{PATIENCE} misses'
    return (f'<td class="c {cls}"><div class="best">{best:.1f}<span>%</span></div>'
            f'<div class="meta">best @{bstep} · {"stopped" if done(r["status"]) else "step"} {cur}</div>'
            f'<div class="bar"><i style="width:{min(cur, 1000) / 10:.1f}%"></i></div><div class="tag">{tag}{" · " + r["seed_note"] if r.get("seed_note") else ""} {wb(r.get("wandb"))}</div></td>')


def topk_results():
    """The r2 board's near-best checkpoint x32 results per run: <plan root>/run-board/topk_results.json, written there by the
    plan-directory script topk_results.py. {} for the boards that do not use it and before that file exists."""
    p = SUP / 'run-board' / 'topk_results.json'
    return json.loads(p.read_text()) if SCATTER_SPLIT and p.exists() else {}


def build(out_path):
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    sw, op = sweep_runs(cache), opd_runs(cache)
    abl = ablation_runs(cache)
    ncache = json.loads(NLL_CACHE.read_text()) if NLL_CACHE.exists() else {}
    nll = {}
    for fam, _, pat, sub in ABL:
        for b, *_ in BANDS:
            rid = pat.format(b=b)
            d = SUP / sub / 'runs' / rid
            if d.exists():
                nll[rid] = smooth(nll_series(d, ncache))
    NLL_CACHE.write_text(json.dumps(ncache))
    ev = json.loads(EVALS.read_text())['evals'] if EVALS.exists() else {}
    def evs(rid):  # (mean@32 fraction, pass@32 fraction) when the x32 eval has finished, else None; 'pending' if submitted
        e = ev.get(rid)
        if not e: return None
        if 'summary' not in e: return 'pending'
        return (e['summary']['mean_at_n'] / 100, e['summary']['pass_at_k']['32'] / 100)
    def evcell(rid):
        x = evs(rid)
        return '' if x is None else ('<span class="muted">running</span>' if x == 'pending' else f'<b>{x[0] * 100:.2f}%</b> · {x[1] * 100:.1f}%')
    CACHE.write_text(json.dumps(cache))
    now = datetime.now(timezone.utc)

    # summary strip
    evjobs = []
    for e in ev.values():
        st = state(EVALS.parent / 'jobs' / e['name'])
        evjobs.append({'id': e['name'], 'status': 'COMPLETED_RECEIPTS' if 'summary' in e else st['status'], 'gpus': 1, 'borrow': True})
    alljobs = list(sw.values()) + list(op.values()) + evjobs + [r for r in abl.values() if COUNT_ABLATION_JOBS and r['family'] == 'live']
    running = [r for r in alljobs if r['status'] == 'IN_PROGRESS']
    queued = [r for r in alljobs if r['status'] == 'QUEUED']
    bad = [r for r in alljobs if r['status'] in ('FAILED', 'CANCELED', 'RELAUNCHING_MISSING_COMPLETION')]
    gf = sum(r['gpus'] for r in running if not r['borrow']); gt = sum(r['gpus'] for r in running if r['borrow'])
    jf = sum(1 for r in running if not r['borrow']); jt = len(running) - jf
    sdone = sum(done(r['status']) for r in sw.values()); odone = sum(done(r['status']) for r in op.values())
    strip = ''.join(f'<div class="stat"><b>{a}</b><span>{b}</span></div>' for a, b in [
        (len(running), 'running jobs'), (len(queued), 'queued jobs'), (gf + gt, 'H100s in use'),
        (f'{jf} / {gf}', 'borrowing false: jobs / GPUs'), (f'{jt} / {gt}', 'borrowing true: jobs / GPUs'),
        (f'{sdone}/{len(sw)}', 'RL sweep runs finished'), (f'{odone}/{len(op)}', 'OPD runs finished'),
        (f'{sum(1 for e in ev.values() if "summary" in e)}/{len(ev)}', '×32 evals finished'),
        (len(bad), 'failed / waiting to relaunch')])

    # sweep grid
    rows = []
    for key, name, mbs in SIZES:
        for i, mb in enumerate(mbs):
            gg = 4 if NEW_RUNG.get(key) == mb else 16
            r0 = sw[f'q3-{key}-{INFIX}-{BANDS[0][0]}-mb{mb}-g{gg}-s42']
            gp = max(sw[f'q3-{key}-{INFIX}-{b}-mb{mb}-g{gg}-s42']['gpus'] for b, *_ in BANDS)
            head = (f'<th class="rh">{"<b>" + name + "</b>" if i == 0 else ""}<span class="mb">mb {mb:,}</span>'
                    f'<span class="sub">rollout {2 * mb:,} · {2 * mb // gg} prompts × {gg}</span>'
                    f'<span class="sub">{gp} GPU{"s" if gp > 1 else ""}/run · borrow {"true" if r0["borrow"] else "false"}</span></th>')
            rows.append(f'<tr class="{"grp" if i == 0 else ""}">{head}' +
                        ''.join(sweep_cell(sw[f'q3-{key}-{INFIX}-{b}-mb{mb}-g{gg}-s42']) for b, *_ in BANDS) + '</tr>')

    # watch list
    watch = []
    for r in sw.values():
        if r['status'] == 'IN_PROGRESS' and r['es']:
            step, best, bstep, miss = r['es']
            nm = f'{label(r["size"])} {r["band"].replace("_", " ")} · mb {r["mb"]:,}'
            if miss >= PATIENCE * 2 // 3:
                watch.append((0, f'<div class="card"><h3><span class="pill watch">near stop</span>{nm}</h3><p>Best {best * 100:.2f}% at step {bstep}; '
                                 f'now step {r["step"]} with {miss}/{PATIENCE} misses. Stops at step ~{step + 10 * (PATIENCE - miss)} without a new best.</p></div>'))
            elif r['step'] >= 800 and step - bstep <= 20:
                watch.append((1, f'<div class="card"><h3><span class="pill run">near 1000 cap</span>{nm}</h3><p>Still setting bests '
                                 f'({best * 100:.2f}% at step {bstep}); at step {r["step"]} it will likely end at the 1000-step cap.</p></div>'))
    watch = ''.join(c for _, c in sorted(watch)) or '<p class="note">No sweep run is within 5 validations of early stopping or near the step cap.</p>'

    # finished sweep runs
    fin = []
    for r in sorted(sw.values(), key=lambda r: (r['size'], [b for b, *_ in BANDS].index(r['band']), r['mb'])):
        if done(r['status']) and r['es']:
            step, best, bstep, _ = r['es']
            fin.append(f'<tr><td>{label(r["size"])} {r["band"].replace("_", " ")} · mb {r["mb"]:,} {wb(r.get("wandb"))}</td><td>{best * 100:.2f}%</td>'
                       f'<td>{bstep}</td><td>{max(step, r["step"])}</td><td>{"step cap" if max(step, r["step"]) >= 1000 else "early stop"}</td><td>{evcell(r["id"])}</td></tr>')
    fin = ''.join(fin)

    # best direct RL per (student size, band) from the sweep, for OPD reference lines
    direct = {}
    for r in sw.values():
        if r['val']:
            k = (r['size'], r['band'])
            b = max(v for _, v in r['val'])
            if b > direct.get(k, (0, ''))[0]:
                direct[k] = (b, f'mb {r["mb"]:,}', done(r['status']))

    # OPD table
    otab = []
    order = {'4b': 0, '1p7b': 1}
    for r in sorted(op.values(), key=lambda r: (order[r['tsize']], r['ssize'] != '1p7b', [b for b, *_ in BANDS].index(r['band']), r['tmb'])):
        init = dict(r['val']).get(0)
        if r['es']:
            step, best, bstep, miss = r['es']
            bcell, scell = f'{best * 100:.2f}% @{bstep}', f'{miss}/10'
        elif r['val']:
            s, b = max(r['val'], key=lambda x: x[1]); bcell, scell = f'{b * 100:.2f}% @{s}', '–'
        else:
            bcell, scell = '–', '–'
        d = direct.get((r['ssize'], r['band']))
        tw = sw.get(r['teacher'], {}).get('wandb')
        otab.append(f'<tr><td>{label(r["tsize"])} {r["band"].replace("_", " ")} · mb {r["tmb"]:,} {wb(tw, "teacher W&amp;B")}<span class="sub2">teacher {r["tbest"] * 100:.1f}% @{r["tbest_step"]}</span></td>'
                    f'<td>{label(r["ssize"])} {wb(r.get("wandb"))}</td><td>{pill(r["status"], r["es"], 10)}</td><td>{min(r["step"], 250)}/250</td>'
                    f'<td>{"" if init is None else f"{init * 100:.1f}%"}</td><td><b>{bcell}</b></td><td>{scell}</td>'
                    f'<td>{"" if not d else f"{d[0] * 100:.1f}% ({d[1]}{"" if d[2] else ", running"})"}</td><td>{evcell(r["id"])}</td></tr>')
    otab = ''.join(otab)

    # curve payloads
    curves = {k: [[s, round(v, 4)] for s, v in r['val']] for k, r in {**sw, **op, **abl}.items()}
    curvesf = {k: [[s, float('%.4g' % f), round(v, 4)] for s, f, v in r['flops'] if s > 0] for k, r in {**sw, **abl}.items()}
    cum = {k: r['cum'] for k, r in {**sw, **abl}.items()}
    for rid, pts in nll.items():
        curves[rid + '#nll'] = [[st, round(v, 5)] for st, v in pts]
        c = cum.get(rid, {})
        curvesf[rid + '#nll'] = [[st, float('%.4g' % c[st]), round(v, 5)] for st, v in pts if st in c]
    # finished runs, plus the r1 TIS runs (all finished or stopped for the IcePop rerun)
    donev = [k for k, r in {**sw, **op, **abl}.items() if done(r['status']) or r.get('family') == 'tis']
    donev += [k + '#nll' for k in donev if k + '#nll' in curves]
    sweep_cfg = {'modes': ['step', 'resp', 'flops'], 'xmax_step': 1000, 'rows': [
        {'label': f'Qwen3-{name}-Base RL', 'legend': legend_of(key),
         'panels': [{'title': bn, 'series': [{'id': f'q3-{key}-{INFIX}-{b}-mb{mb}-g{4 if NEW_RUNG.get(key) == mb else 16}-s42', 'slot': slot_of(key, mb),
                                              'label': f'mb {mb:,}' + (' · group 4' if NEW_RUNG.get(key) == mb else ''), 'rb': 2 * mb}
                                              for mb in mbs]} for b, bn, _ in BANDS]} for key, name, mbs in SIZES]}
    abl_cfg = {'modes': ['step', 'resp', 'flops'], 'xmax_step': 1000, 'rows': [
        {'label': 'Qwen3-4B-Base RL · minibatch 256 · policy objective', 'legend': [x[1] for x in ABL],
         'panels': [{'title': bn, 'series': [{'id': x[2].format(b=b), 'slot': i, 'label': x[1], 'rb': 512} for i, x in enumerate(ABL)]}
                    for b, bn, _ in BANDS]},
        {'label': 'Entropy estimate: sampled-token NLL (10-step mean, log scale)', 'legend': [x[1] for x in ABL], 'ykind': 'nll',
         'panels': [{'title': bn, 'series': [{'id': x[2].format(b=b) + '#nll', 'slot': i, 'label': x[1], 'rb': 512} for i, x in enumerate(ABL)]}
                    for b, bn, _ in BANDS]}]}
    opd_rows = []
    for tsize, ssize in OPD_PAIRS:
        mbs = dict((k, m) for k, _, m in SIZES)[tsize]
        panels = []
        for b, bn, _ in BANDS:
            # 4x-batch OPD reruns (run ids containing 'x4-') reuse the teacher colors on dashed lines (slots 3-5)
            series = [{'id': r['id'], 'slot': slot_of(tsize, r['tmb']) + (((1 if NEW_RUNG.get(tsize) == r['tmb'] else 3)) if 'x4-' in r['id'] else 0),
                       'label': f'teacher mb {r["tmb"]:,}' + (' · 4× OPD batch' if 'x4-' in r['id'] else ''), 'rb': 64}
                      for r in op.values() if r['tsize'] == tsize and r['ssize'] == ssize and r['band'] == b]
            d = direct.get((ssize, b))
            # dashed reference lines: one per student direct-RL run (same size, band) with a finished x32 eval (mean@32)
            refs = sorted(({'y': evs(r['id'])[0], 'label': f'mb {r["mb"]:,}'} for r in sw.values()
                           if r['size'] == ssize and r['band'] == b and isinstance(evs(r['id']), tuple)), key=lambda x: -x['y'])
            panels.append({'title': bn, 'series': sorted(series, key=lambda s: s['slot']), 'refs': refs})
        legend = [dict(l, label='teacher ' + l['label']) for l in legend_of(tsize)]
        if any('x4-' in s_['id'] for p_ in panels for s_ in p_['series']):
            legend += [dict(l, label='teacher ' + l['label']) for l in legend_of(tsize, ' · 4× OPD batch')]
        opd_rows.append({'label': f'{label(tsize)} RL teacher → Qwen3-{label(ssize)}-Base', 'legend': legend, 'panels': panels})
    opd_cfg = {'modes': ['step'], 'xmax_step': 250, 'rows': opd_rows}

    # best-score vs compute scatter per (student size, band): finished direct RL and finished OPD runs, y = split-sample x32
    TK = topk_results()

    def yfields(rid, val):
        if rid in TK:
            return {'y': TK[rid]['split'] / 100, 'eval': True, 'p32': None, 'best32': TK[rid]['best_ckpt'] / 100, 'n': TK[rid]['n']}
        e = evs(rid); ok = isinstance(e, tuple)
        return {'y': e[0] if ok else val, 'eval': ok, 'p32': e[1] if ok else None}
    kinds = {'rl': 0, '1p7b': 1, '4b': 2}
    scatter_rows = []
    for ssize in SCATTER_STUDENTS:
        panels = []
        for b, bn, _ in BANDS:
            pts, pending = [], 0
            for r in sw.values():
                if r['size'] != ssize or r['band'] != b:
                    continue
                if not (done(r['status']) and r['es']):
                    pending += 1; continue
                bstep = r['es'][2]
                if SCATTER_SPLIT and r['id'] not in TK:      # only runs with the near-best x32 re-evaluation
                    pending += 1; continue
                if bstep in r['cum']:
                    pts.append({'x': r['cum'][bstep], 'k': 0, 'label': f'direct RL, mb {r["mb"]:,}', 'step': bstep, 'val': r['es'][1],
                                'detail': f'RL best @ step {bstep}', **yfields(r['id'], r['es'][1])})
            for r in op.values():
                if r['ssize'] != ssize or r['band'] != b:
                    continue
                if not (done(r['status']) and r['val']):
                    pending += 1; continue
                bstep, best = (r['es'][2], r['es'][1]) if r['es'] else max(r['val'], key=lambda x: x[1])
                t = sw[r['teacher']]
                ocum = opd_cum_flops(ssize, r['tsize'], r['rows'], max(bstep, 1))
                if SCATTER_SPLIT and r['id'] not in TK:
                    pending += 1; continue
                if r['tbest_step'] in t['cum'] and bstep in ocum:
                    tf, of = t['cum'][r['tbest_step']], ocum[bstep]
                    pts.append({'x': tf + of, 'k': kinds[r['tsize']], 'step': bstep, 'val': best, **yfields(r['id'], best),
                                'label': f'OPD from {label(r["tsize"])} RL mb {r["tmb"]:,}',
                                'detail': f'teacher {tf / 1e18:.2f} EF (to RL step {r["tbest_step"]}) + OPD {of / 1e18:.2f} EF (to OPD step {bstep})'})
            panels.append({'title': bn, 'pts': pts, 'pending': pending})
        scatter_rows.append({'label': f'Student Qwen3-{label(ssize)}-Base', 'kinds': [0, 1, 2] if ssize == '0p6b' else [0, 2], 'panels': panels})
    scatter_cfg = {'rows': scatter_rows, 'kindLabels': ['Direct RL (student)', 'OPD from 1.7B RL teacher', 'OPD from 4B RL teacher'],
                   'pendingLabel': 'running or not yet re-evaluated' if SCATTER_SPLIT else 'still running'}

    # near-best checkpoint re-evaluation table (topk_results.py output)
    tk = {k: v for k, v in TK.items() if v['band'] in SHOWN_BANDS}
    order = {'0p6b': 0, '1p7b': 1, '4b': 2}; bo = {b: i for i, (b, *_) in enumerate(BANDS)}
    def tkey(rid):
        r = tk[rid]
        if r['kind'] == 'rl':
            return (0, order[rid.split('-')[1]], bo[r['band']], int(rid.split('-mb')[1].split('-')[0]))
        t = rid.split('-')
        return (1, order[rid.rsplit('-to-', 1)[1][:4]], order[t[2]], bo[r['band']], int(rid.split('-mb')[1].split('-')[0]))
    def tname(rid):
        r = tk[rid]
        if r['kind'] == 'rl':
            return f'RL {label(rid.split("-")[1])} {r["band"].replace("_", " ")} · mb {int(rid.split("-mb")[1].split("-")[0]):,}'
        t = rid.split('-')
        return (f'OPD {label(t[2])} → {label(rid.rsplit("-to-", 1)[1][:4])} {r["band"].replace("_", " ")} · teacher mb '
                f'{int(rid.split("-mb")[1].split("-")[0]):,}')
    trows = []
    for rid in sorted(tk, key=tkey):
        r = tk[rid]; d = r['split'] - r['best_ckpt']
        cands = ', '.join(f'{c["step"]}: {c["x32"]:.1f}' for c in r['candidates'])
        trows.append(f'<tr><td>{tname(rid)}</td><td>{r["n"]}</td><td>{r["best_ckpt"]:.2f} <span class="sub2">@{r["best_step"]}</span></td>'
                     f'<td><b>{r["split"]:.2f}</b></td><td>{"+" if d >= 0 else ""}{d:.2f}</td><td>{r["max"]:.2f} <span class="sub2">@{r["max_step"]}</span></td>'
                     f'<td>{r["median"]:.2f}</td><td class="meta">{cands}</td></tr>')
    if tk:
        import statistics as _S
        summ = ' · '.join(f'{k.upper()} ({sum(1 for r in tk.values() if r["kind"] == k)} runs): split − best-ckpt '
                          f'{_S.mean(r["split"] - r["best_ckpt"] for r in tk.values() if r["kind"] == k):+.2f}, max − best-ckpt '
                          f'{_S.mean(r["max"] - r["best_ckpt"] for r in tk.values() if r["kind"] == k):+.2f}' for k in ('rl', 'opd'))
    else:
        summ = 'not computed yet'
    tpl = (TEMPLATES / TEMPLATE).read_text()
    tpl = tpl.replace('%%TOPKSUMMARY%%', summ).replace('%%TOPK%%', ''.join(trows))
    js = (TEMPLATES / 'board_curves.js').read_text()
    html = (tpl.replace('%%ASOF%%', now.strftime('%Y-%m-%d %H:%M UTC')).replace('%%STRIP%%', strip).replace('%%GRID%%', '\n'.join(rows))
            .replace('%%WATCH%%', watch).replace('%%FINISHED%%', fin).replace('%%OPDTABLE%%', otab)
            .replace('%%JS%%', js.replace('%%CURVES%%', json.dumps(curves, separators=(',', ':')))
                     .replace('%%CURVESF%%', json.dumps(curvesf, separators=(',', ':')))
                     .replace('%%DONE%%', json.dumps(donev))
                     .replace('%%SWEEPCFG%%', json.dumps(sweep_cfg, separators=(',', ':')))
                     .replace('%%OPDCFG%%', json.dumps(opd_cfg, separators=(',', ':')))
                     .replace('%%ABLCFG%%', json.dumps(abl_cfg, separators=(',', ':')))
                     .replace('%%SCATTER%%', json.dumps(scatter_cfg, separators=(',', ':')))))
    assert '%%' not in html
    Path(out_path).write_text(html)
    print(f'BUILT {out_path} at {now.isoformat()} running={len(running)} queued={len(queued)} gpus={gf + gt} '
          f'sweep_done={sdone}/{len(sw)} opd_done={odone}/{len(op)} evals_done={sum(1 for e in ev.values() if "summary" in e)}/{len(ev)} '
          f'bad={len(bad)}{" " + ",".join(r["id"] for r in bad) if bad else ""}')


def arg_parser(doc, page=True):
    """The path arguments every run-board entry point takes."""
    ap = argparse.ArgumentParser(description=doc.strip().split('\n')[0])
    if page:
        ap.add_argument('out_html')
        ap.add_argument('--template-dir', help='page templates (default: templates/ next to build.py)')
    ap.add_argument('--plan-root', required=True, help='the .scale_train_supervisors directory with the plan dirs (read only)')
    ap.add_argument('--cache-dir', required=True, help='local directory for the parse caches and the S3 grade cache (not EFS)')
    return ap


if __name__ == '__main__':
    a = arg_parser(__doc__).parse_args()
    configure(a.plan_root, a.cache_dir, a.template_dir)
    build(a.out_html)
