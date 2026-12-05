"""Top-k checkpoint x32 results (split-sample) of the TIS r3 / r4 0.6B and 1.7B student runs.

Read from the x32 eval plans (<plan root>/qwen3-v2-tis-r{3,4}-eval32-topk-*/plan-b*.json) and their grades.json objects on S3.
Per run, over the candidates whose x32 eval has finished: split = 2-fold split-sample estimate (pick the candidate with the
best mean on samples 1-16 and score it on 17-32, and vice versa, then average; unbiased for any number of candidates),
max / median of the full 32 samples, and the x32 score of the best-validation checkpoint. S3 access is read only (one listing
per eval root, one download per grades.json); downloaded grades are cached in <cache dir>/grades.

  cd rl-distill-scripts
  python -m analysis.run_board.top5_r3 --plan-root <repo>/.scale_train_supervisors --cache-dir /dev/shm/run-board"""
import json, statistics as S

from . import build as B

# eval plan dirs under the plan root; r4 (easy / extreme, pin 252cb245) has its own eval root
EVDS = ('qwen3-v2-tis-r3-eval32-topk-20261118', 'qwen3-v2-tis-r4-eval32-topk-20261120')
BUCKET = 'scale-ml'
G4_SUBST = {'q3-4b-v2tis-extreme-mb16-g4-s42': 'q3-4b-v2tis-extreme-mb16-g4-s43',
            'q3-1p7b-v2tis-extreme-mb32-g4-s42': 'q3-1p7b-v2tis-extreme-mb32-g4-s43'}
s3 = None


def client():
    """S3 client on the default credential chain (AWS_PROFILE selects a profile), created on first use."""
    global s3
    if s3 is None:
        import boto3
        s3 = boto3.client('s3', region_name='us-west-2')
    return s3


def _existing(prefix):
    keys = set()
    for page in client().get_paginator('list_objects_v2').paginate(Bucket=BUCKET, Prefix=prefix):
        keys |= {o['Key'] for o in page.get('Contents', []) if o['Key'].endswith('/grades.json')}
    return keys


def _grades(key):
    p = B.CACHE_DIR / 'grades' / key.replace('/', '__')
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(client().get_object(Bucket=BUCKET, Key=key)['Body'].read())
    return [q['acc'] for q in json.loads(p.read_text())]


def _mean(rows, lo, hi):
    return 100 * sum(sum(r[lo:hi]) for r in rows) / (len(rows) * (hi - lo))


def results(evds=None):
    """-> ({run id: split / max / median / best-validation x32 and the candidates}, finished evals, planned evals) for the
    launched plan-b*.json plans of the eval dirs (default EVDS)."""
    plans = [json.loads(p.read_text()) for d in evds or EVDS for p in sorted((B.SUP / d).glob('plan-b*.json'))]
    plans = [p for p in plans if p.get('launched_at')]
    if not plans:
        return {}, 0, 0
    # roots: each plan's eval root + the root of every candidate summary (reused candidates point at older eval dirs)
    roots = {p['eval_root'] for p in plans} | {'s3://' + '/'.join(c['summary_uri'][5:].split('/')[:4]) for p in plans for r in p['runs'] for c in r['candidates']}
    have = set().union(*(_existing(root[5:].split('/', 1)[1] + '/') for root in roots))
    latest = {}                            # a continued run re-planned in a later batch: its newest top-5 replaces the old one
    for p in sorted(plans, key=lambda p: p.get('batch', 1)):
        for r in p['runs']:
            latest[r['run_id']] = r
    out, n_tasks, n_done = {}, 0, 0
    for r in latest.values():
        cands = []
        for c in r['candidates']:
            n_tasks += 1
            key = c['summary_uri'][5:].split('/', 1)[1].rsplit('/', 1)[0] + '/grades.json'
            if key in have:
                n_done += 1
                g = _grades(key)
                cands.append({'step': c['step'], 'val': 100 * c['validation'], 'full': _mean(g, 0, 32), 'a': _mean(g, 0, 16), 'b': _mean(g, 16, 32)})
        if not cands:
            continue
        fa = max(cands, key=lambda c: c['a']); fb = max(cands, key=lambda c: c['b'])
        mx = max(cands, key=lambda c: c['full'])
        bv = max(cands, key=lambda c: (c['val'], -c['step']))
        out[r['run_id']] = {'kind': r['kind'], 'band': r['band'], 'size': r['size'], 'n': len(cands), 'n_total': len(r['candidates']),
                            'split': round((fa['b'] + fb['a']) / 2, 2), 'split_steps': sorted({fa['step'], fb['step']}),
                            'max': round(mx['full'], 2), 'max_step': mx['step'], 'median': round(S.median(c['full'] for c in cands), 2),
                            'bestval_step': bv['step'], 'bestval_val': round(bv['val'], 2), 'bestval_x32': round(bv['full'], 2),
                            'candidates': [{'step': c['step'], 'val': round(c['val'], 2), 'x32': round(c['full'], 2)} for c in cands],
                            'training': r.get('partial_last_step') if r.get('partial') else None}
    for shown, sub in G4_SUBST.items():     # board shows the seed-43 rerun in the seed-42 g4 extreme cell (build_tis_r3.G4_SUBST)
        out.pop(shown, None)
        if sub in out:
            out[shown] = out.pop(sub)
    return out, n_done, n_tasks


if __name__ == '__main__':
    a = B.arg_parser(__doc__, page=False).parse_args()
    B.configure(a.plan_root, a.cache_dir)
    res, d, t = results()
    print(f'{d}/{t} evals done, {len(res)} runs with results')
    for k, v in sorted(res.items()):
        print(k, v['n'], '/', v['n_total'], 'split', v['split'], 'max', v['max'], 'bestval', v['bestval_val'], '->', v['bestval_x32'])
