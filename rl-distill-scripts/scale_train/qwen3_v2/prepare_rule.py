"""Plan and launch the x32 evals of the paper-rule checkpoints (rule.py) of finished RL runs.

Groups (--group):
  r4 | r3  the 24 group-16 seed-42 sweep runs (4B mb64/256/1024, 1.7B mb128/512/2048): r4 = easy + extreme, r3 = medium + hard
           (dataset bands `hard` / `very_hard`). One batch per group, because the two groups use different dataset pins.
  seeds    finished extreme small-batch seed-43 / 44 reruns (plan dir `seeds`), r4 pin: --only RUN_IDS --tag TAG, one plan
           per rerun. Their ids are not sweep runs, so they stay off the seed-42 Pareto panels of the board.
  extra    one finished run of another sweep directory, ranked as the smallest batch size (START 100):
           --run-dir PLAN_DIR --only RUN_ID --tag TAG; the pin follows its band.
A rule checkpoint that already has x32 grades on S3 (under this eval root, or under the r3 / r4 top-5 eval roots, same protocol)
is reused, not re-run. Writes plan-<tag>.json (every rule checkpoint with its summary_uri, done or not; the board reads these),
tasks-<tag>.json (the eval manifest) and <tag>/dry-run.log; the tag of groups r4 / r3 is rule-<group>. Tasks run 4B first, cheap
checkpoints first. With --launch the files go into the rule-evals plan directory, the manifest is uploaded and the supervisor
started; it needs --authorization TEXT (who approved the launch and when), which is recorded in the plan. Without --launch the
launcher is only dry-run and the files go to a new temporary directory, whose path is printed: a dry run writes nothing into the
plan directory. A plan that is already launched (its plan file has launched_at, or <tag>/state.json exists) is left untouched.
Usage: prepare_rule.py --group r4|r3|seeds|extra [--only IDS] [--tag TAG] [--run-dir DIR] [--borrow] [--launch --authorization TEXT]"""
import hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path

import eval_common as G
import plan_dirs as P
import rule
import run_board

HERE = P.plan_dir('rule_evals')
NAME = 'q3-tis-rule-evals'


def main():
    P.usage(__doc__)
    auth = P.launch_authorization()
    g = sys.argv[sys.argv.index('--group') + 1]; tag = f'rule-{g}'
    if g == 'seeds' and not {'--only', '--tag'} <= set(sys.argv):
        sys.exit('--group seeds needs --only RUN_IDS --tag TAG: the seed reruns are planned one plan per rerun')
    SEEDS = P.plan_dir('seeds')
    GR = dict(G.GROUPS['r4'], bands={'extreme': 'extreme'}, runs=SEEDS / 'runs') if g == 'seeds' else G.GROUPS.get(g)
    if g == 'extra':
        XD = Path(sys.argv[sys.argv.index('--run-dir') + 1]).resolve(); XID = sys.argv[sys.argv.index('--only') + 1]
        XB = json.loads((XD / 'runs' / XID / 'run.json').read_text())['difficulty']
        GR = dict(G.GROUPS['r4' if XB in ('easy', 'extreme') else 'r3'], bands={XB: XB}, runs=XD / 'runs')
        tag = sys.argv[sys.argv.index('--tag') + 1]
    old = {}
    for d in G.OLD_EVAL_DIRS:
        for p in d.glob('plan-b*.json'):
            pj = json.loads(p.read_text())
            if pj.get('launched_at'):
                for r in pj['runs']:
                    for c in r['candidates']:
                        old.setdefault(c['name'], c['summary_uri'])
    roots = {G.EVAL_S3} | {json.loads(p.read_text())['eval_root'] for d in G.OLD_EVAL_DIRS for p in d.glob('plan-b*.json')}
    have = set().union(*(G.existing_grades(r) for r in roots))
    key = lambda uri: uri[5:].split('/', 1)[1].rsplit('/', 1)[0] + '/grades.json'
    cells = [(size, i, mb, 's42') for size in ('4b', '1p7b') for i, mb in enumerate(rule.MBS[size])]
    if g == 'extra':
        runs = run_board.sweep_runs(XD)
        st = json.loads((XD / 'runs' / XID / 'state.json').read_text())['status']
        assert st.startswith('COMPLETED'), (XID, st)
        p_ = XID.split('-'); cells = [(p_[1], 0, int(XID.split('-mb')[1].split('-')[0]), p_[-1])]
    elif g == 'seeds':
        runs = run_board.sweep_runs(SEEDS)
        only = sys.argv[sys.argv.index('--only') + 1].split(',')
        cells = [(size, 0, rule.MBS[size][0], sd) for size in ('4b', '1p7b') for sd in ('s43', 's44')
                 if f'q3-{size}-v2tis-extreme-mb{rule.MBS[size][0]}-g16-{sd}' in only]
        tag = sys.argv[sys.argv.index('--tag') + 1]
        for size, _, mb, sd in cells:
            st = json.loads((SEEDS / 'runs' / f'q3-{size}-v2tis-extreme-mb{mb}-g16-{sd}' / 'state.json').read_text())['status']
            assert st.startswith('COMPLETED'), (size, sd, st)
    else:
        runs = run_board.sweep_runs(P.plan_dir('r3'), P.plan_dir('r4'))
    tasks, plan, reused = [], [], 0
    for size, i, mb, sd in cells:
        for name, band in GR['bands'].items():
            rid = f'q3-{size}-v2tis-{band}-mb{mb}-g16-{sd}'
            val, cum = dict(runs[rid]['val']), runs[rid]['cum']
            rj = json.loads((GR['runs'] / rid / 'run.json').read_text())
            st = rule.steps(val, i)
            for step in st:
                tname = f'{rid}-s{step}'.lower()
                uri = f'{G.EVAL_S3}/{tname}/{band}/summary.json'
                if key(uri) not in have and old.get(tname) and key(old[tname]) in have:
                    uri = old[tname]
                entry = {'run_id': rid, 'band_name': name, 'band': band, 'size': size, 'mb': mb, 'step': step, 'flops': cum[step],
                         'validation': val[step], 'optimal': step == st[-1], 'name': tname, 'summary_uri': uri}
                plan.append(entry)
                if key(uri) in have:
                    reused += 1; continue
                hf = f"{rj['env']['FULL_CHECKPOINT_S3_URI']}/global_step_{step}/actor/huggingface"
                assert G.s3_exists(f'{hf}/model.safetensors'), hf
                tasks.append({'name': tname, 'band': band, 'source': f's3:{hf}', 'roles': ['rule_checkpoint'], 'step': step,
                              'validation_pct': 100 * val[step], 'training_id': rid, 'family': 'rl',
                              'training_wandb_path': 'rl-distill/DAPO/' + rj['env']['WANDB_RUN_ID']})
    order = {'8b': 0, '4b': 1, '1p7b': 2}
    tasks.sort(key=lambda t: (order[t['training_id'].split('-')[1]], t['step'], t['name']))   # largest model first, cheap checkpoints first
    plan_p, d = HERE / f'plan-{tag}.json', HERE / tag
    if P.launched(d, plan_p):
        print('plan', tag, 'already launched; not overwriting' + ('' if auth else ' (dry check only)')); return
    out = HERE
    if auth is None:
        out = Path(tempfile.mkdtemp(prefix=f'q3-{tag}-dry-')); print('dry run: plan files are written to', out)
    rec = {'doc': __doc__, 'rule_doc': rule.__doc__, 'group': g, 'grid': 50, 'rule': True, 'eval_root': G.EVAL_S3, 'candidates': plan,
           'n_tasks': len(tasks), 'n_reused': reused, 'prepared_at': G.now()}
    print('group', g, 'rule checkpoints', len(plan), 'reused', reused, 'tasks', len(tasks))
    if not tasks:
        (out / plan_p.name).write_text(json.dumps(rec, indent=2) + '\n'); return
    if GR['manifest_bands']:
        from huggingface_hub import hf_hub_download
        m = json.loads(Path(hf_hub_download(G.V2_REPO, 'manifest.json', repo_type='dataset', revision=GR['revision'])).read_text())
        vsha = {b: m['files'][b]['validation']['sha256'] for b in GR['manifest_bands']}
    else:
        vsha = G.validation_sha256()
    protocol = dict(G.PROTOCOL, dataset_repo=G.V2_REPO, dataset_revision=GR['revision'], validation_sha256=vsha,
                    interpretation='Rule-selected checkpoints re-evaluated on their own v2 validation questions with 32 fresh samples; not an independent test set.')
    manifest = {'schema_version': 1, 'run': NAME, 'tasks': tasks, 'protocol': protocol,
                'evaluator': {'entrypoint': 'rl-distill-scripts/scale_train/run_qwen3_passk32_evals_st.sh', 'code_s3_uri': GR['code'], 'image': P.IMAGE}}
    raw = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode(); digest = hashlib.sha256(raw).hexdigest()
    (out / f'tasks-{tag}.json').write_bytes(raw)
    chk = subprocess.run([P.PYTHON, P.MANIFEST_CHECKER, str(out / f'tasks-{tag}.json'), '--sha256', digest], capture_output=True, text=True)
    assert chk.returncode == 0 and len(chk.stdout.splitlines()) == len(tasks), chk.stdout[-500:] + chk.stderr
    murl = f'{G.EVAL_S3}/manifests/tasks-{digest}.json'
    env = {'SCALE_CLUSTER': 'eks', 'EVAL_N': '32', 'EVAL_S3': G.EVAL_S3, 'EVAL_TP': '1', 'EVAL_OWN_NLL': 'true',
           'EVAL_TASK_MANIFEST_S3_URI': murl, 'EVAL_TASK_MANIFEST_SHA256': digest,
           'WANDB_ENTITY': 'rl-distill', 'WANDB_PROJECT': 'DAPO', 'WANDB_ORG': 'jwwei-carnegie-mellon-university-org',
           'GEMMA4_VLLM_WHEEL_S3_URI': P.WHEEL, 'GEMMA4_VLLM_WHEEL_SHA256': P.WHEEL.split('/')[-2]}
    launch = ['/usr/bin/python3', P.LAUNCHER, '--cluster', 'eks', '--n-instances', '1',
              '--gpus-per-instance', '4', '--priority', 'high', '--team', 'egp', '--product', 'train.enterprise_rlvr',
              '--active-deadline-hours', '96', '--image', P.IMAGE, '--code-s3-uri', GR['code'],
              '--run-file', 'run_qwen3_passk32_evals_st.sh', '--job-name', f'q3ei-{tag}', '--dotenv', P.DOTENV,
              '--env-vars', ','.join(f'{k}={v}' for k, v in env.items())]
    if '--borrow' in sys.argv:   # preemptible pool; without it the job runs on the dedicated (borrowing false) pool
        launch.append('--allow-borrowing')
    markers = sum((['--completion-marker-s3-uri', f'{G.EVAL_S3}/{t["name"]}/{t["band"]}/summary.json'] for t in tasks), [])
    (out / tag).mkdir(exist_ok=True)
    sup = [P.SDK_PYTHON, P.SUPERVISOR,
           '--name', f'{NAME}-{tag}', '--relaunch-on-cancel', '--relaunch-on-failure', '--max-relaunches', '20',
           '--quick-cancel-seconds', '300', '--max-quick-cancels', '3', '--failure-backoff-seconds', '900', '--max-failure-backoff-seconds', '3600',
           '--launch-log', str(d / 'launch.log'), '--monitor-log', str(d / 'monitor.log'), '--state-file', str(d / 'state.json'),
           '--stop-file', str(d / 'STOP'), '--pod-log-dir', str(d / 'pod-logs')] + markers + ['--'] + launch
    dr = subprocess.run(launch + ['--dry-run'], cwd=P.ROOT, capture_output=True, text=True)
    (out / tag / 'dry-run.log').write_text(dr.stdout + dr.stderr)
    assert dr.returncode == 0 and 'dry-run: not launching ScaleTrain job' in dr.stdout + dr.stderr, dr.stdout[-500:] + dr.stderr[-500:]
    rec.update(manifest_s3_uri=murl, manifest_sha256=digest, launch_argv=launch, supervisor_argv=sup)
    assert auth is None or not P.launched(d, plan_p), f'plan {tag} was launched while it was being prepared'
    (out / plan_p.name).write_text(json.dumps(rec, indent=2) + '\n')
    if auth is not None:
        b, k = G.split(murl); G.s3().put_object(Bucket=b, Key=k, Body=raw, ContentType='application/json')
        p = subprocess.Popen(sup, cwd=P.ROOT, stdout=open(d / 'supervisor.out', 'ab'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True, env=P.supervisor_env())
        rec.update(status='SUPERVISOR_STARTED', supervisor_pid=p.pid, launched_at=G.now(), authorization=auth)
        plan_p.write_text(json.dumps(rec, indent=2) + '\n')
        print('launched supervisor', p.pid)


if __name__ == '__main__':
    os.umask(0o077)
    main()
