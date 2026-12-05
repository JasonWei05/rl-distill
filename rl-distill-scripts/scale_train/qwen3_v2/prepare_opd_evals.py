"""Plan and launch one batch of top-3 x32 evals of the rule-teacher OPD students.

Every finished run in the OPD plan directory (launch_opd.py) that no launched batch covers yet gets its 3 highest-validation
checkpoints (val x16 every 5 steps; ties -> earlier step) re-evaluated x32; the headline number is the 2-fold split-sample
estimate over those 3. The three rule teachers that already had an OPD run before the rule (REUSE: medium mb64 @550, hard mb256
@450, extreme mb256 @1050) reuse that run's top-5 x32 evals, restricted to its top 3; they are recorded in the first batch of
their group and add no tasks. Same protocol and evaluator as the rule evals (eval_common.py). One batch = one group = one
dataset pin: --group r3 (medium + hard) or r4 (easy + extreme). Writes plan-b<N>.json (run -> candidates -> summary_uri),
tasks-b<N>.json and b<N>/dry-run.log; nothing is written when there are no tasks, or when batch N is already launched (its plan
file has launched_at, or b<N>/state.json exists).
  --only RUN_IDS  restrict the batch to these runs (comma separated); no REUSE entries
  --borrow        submit to the borrowing pool (default: borrowing false)
  --launch --authorization TEXT  write the files into the OPD-evals plan directory, upload the manifest and start the
                  supervisor; TEXT (who approved the launch and when) is recorded in the plan
Without --launch the launcher is only dry-run and the files go to a new temporary directory, whose path is printed: a dry run
writes nothing into the plan directory.
Usage: prepare_opd_evals.py --group r3|r4 --launch-batch N [--only IDS] [--borrow] [--launch --authorization TEXT]"""
import hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path

import eval_common as G
import plan_dirs as P
import run_board

HERE = P.plan_dir('opd_evals')
EVAL_S3 = P.s3_prefix('opd_evals')
OPDDIR = P.plan_dir('opd')
K = 3
NAME = 'q3-tis-opdrule-top3-evals'
REUSE = {'q3-opdt3-4b-hard-mb64-to-1p7b-s42': 'hard', 'q3-opdt3-4b-very_hard-mb256-to-1p7b-s42': 'very_hard',
         'q3-opdt3-4b-extreme-mb256-to-1p7b-s42-s42t1050': 'extreme'}


def top(val, k=K):
    return sorted([s for s in val if s > 0], key=lambda s: (-val[s], s))[:k]


def main():
    P.usage(__doc__)
    auth = P.launch_authorization()
    g = sys.argv[sys.argv.index('--group') + 1]; GR = G.GROUPS[g]; bands = set(GR['bands'].values())
    batch = int(sys.argv[sys.argv.index('--launch-batch') + 1])
    plan_p, d = HERE / f'plan-b{batch}.json', HERE / f'b{batch}'
    if P.launched(d, plan_p):
        print('batch', batch, 'already launched; not overwriting'); return
    runs = run_board.opd_runs(OPDDIR)
    prev = set()
    for p in sorted(HERE.glob('plan-b*.json')):
        if P.launched(HERE / p.stem[5:], p):
            prev |= {r['run_id'] for r in json.loads(p.read_text())['runs']}
    tasks, plan = [], []
    for rid, r in sorted(runs.items()):
        if r['band'] not in bands or rid in prev or not r['status'].startswith('COMPLETED'):
            continue
        if '--only' in sys.argv and rid not in sys.argv[sys.argv.index('--only') + 1].split(','):
            continue
        val = dict(r['val']); rj = json.loads((OPDDIR / 'opd-runs' / rid / 'run.json').read_text())
        entry = {'run_id': rid, 'kind': 'opd', 'band': r['band'], 'size': '1p7b', 'candidates': [], 'best_step': top(val)[0]}
        for s in top(val):
            hf = f"{rj['env']['FULL_CHECKPOINT_S3_URI']}/global_step_{s}/actor/huggingface"
            assert G.s3_exists(f'{hf}/model.safetensors'), hf
            name = f'{rid}-s{s}'.lower()
            tasks.append({'name': name, 'band': r['band'], 'source': f's3:{hf}', 'roles': ['near_best_checkpoint'], 'step': s,
                          'validation_pct': 100 * val[s], 'run_best_step': top(val)[0], 'run_best_validation_pct': 100 * val[top(val)[0]],
                          'training_id': rid, 'family': 'opd', 'training_wandb_path': 'rl-distill/DAPO/' + rj['env']['WANDB_RUN_ID']})
            entry['candidates'].append({'step': s, 'validation': val[s], 'name': name, 'summary_uri': f'{EVAL_S3}/{name}/{r["band"]}/summary.json'})
        plan.append(entry)
    for rid, band in REUSE.items():
        if band in bands and rid not in prev and '--only' not in sys.argv:
            for old in G.OLD_EVAL_DIRS:
                for p in old.glob('plan-b*.json'):
                    for r in json.loads(p.read_text())['runs']:
                        if r['run_id'] == rid:
                            cs = sorted(r['candidates'], key=lambda c: (-c['validation'], c['step']))[:K]
                            plan.append(dict(r, candidates=cs, reused_from=str(p)))
            assert any(e['run_id'] == rid for e in plan), rid
    print('group', g, 'batch', batch, 'runs', len(plan), 'tasks', len(tasks))
    if not tasks:
        return
    if GR['manifest_bands']:
        from huggingface_hub import hf_hub_download
        m = json.loads(Path(hf_hub_download(G.V2_REPO, 'manifest.json', repo_type='dataset', revision=GR['revision'])).read_text())
        vsha = {b: m['files'][b]['validation']['sha256'] for b in GR['manifest_bands']}
    else:
        vsha = G.validation_sha256()
    protocol = dict(G.PROTOCOL, dataset_repo=G.V2_REPO, dataset_revision=GR['revision'], validation_sha256=vsha,
                    interpretation='Top-3 validation checkpoints of OPD students re-evaluated on their own v2 validation questions with 32 fresh samples; not an independent test set.')
    manifest = {'schema_version': 1, 'run': NAME, 'tasks': tasks, 'protocol': protocol,
                'evaluator': {'entrypoint': 'rl-distill-scripts/scale_train/run_qwen3_passk32_evals_st.sh', 'code_s3_uri': GR['code'], 'image': P.IMAGE}}
    raw = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode(); digest = hashlib.sha256(raw).hexdigest()
    assert not P.launched(d, plan_p), f'batch {batch} was launched while this plan was being prepared'
    out = HERE
    if auth is None:
        out = Path(tempfile.mkdtemp(prefix=f'q3-opd-evals-b{batch}-dry-')); print('dry run: plan files are written to', out)
    (out / f'tasks-b{batch}.json').write_bytes(raw)
    chk = subprocess.run([P.PYTHON, P.MANIFEST_CHECKER, str(out / f'tasks-b{batch}.json'), '--sha256', digest], capture_output=True, text=True)
    assert chk.returncode == 0 and len(chk.stdout.splitlines()) == len(tasks), chk.stdout[-500:] + chk.stderr
    murl = f'{EVAL_S3}/manifests/tasks-{digest}.json'
    env = {'SCALE_CLUSTER': 'eks', 'EVAL_N': '32', 'EVAL_S3': EVAL_S3, 'EVAL_TP': '1', 'EVAL_OWN_NLL': 'true',
           'EVAL_TASK_MANIFEST_S3_URI': murl, 'EVAL_TASK_MANIFEST_SHA256': digest,
           'WANDB_ENTITY': 'rl-distill', 'WANDB_PROJECT': 'DAPO', 'WANDB_ORG': 'jwwei-carnegie-mellon-university-org',
           'GEMMA4_VLLM_WHEEL_S3_URI': P.WHEEL, 'GEMMA4_VLLM_WHEEL_SHA256': P.WHEEL.split('/')[-2]}
    launch = ['/usr/bin/python3', P.LAUNCHER, '--cluster', 'eks', '--n-instances', '1',
              '--gpus-per-instance', '4', '--priority', 'high', '--team', 'egp', '--product', 'train.enterprise_rlvr',
              '--active-deadline-hours', '96', '--image', P.IMAGE, '--code-s3-uri', GR['code'],
              '--run-file', 'run_qwen3_passk32_evals_st.sh', '--job-name', f'q3ei-opdr-b{batch}', '--dotenv', P.DOTENV,
              '--env-vars', ','.join(f'{k}={v}' for k, v in env.items())]
    if '--borrow' in sys.argv:
        launch.append('--allow-borrowing')
    markers = sum((['--completion-marker-s3-uri', f'{EVAL_S3}/{t["name"]}/{t["band"]}/summary.json'] for t in tasks), [])
    (out / d.name).mkdir(exist_ok=True)
    sup = [P.SDK_PYTHON, P.SUPERVISOR,
           '--name', f'{NAME}-b{batch}', '--relaunch-on-cancel', '--relaunch-on-failure', '--max-relaunches', '20',
           '--quick-cancel-seconds', '300', '--max-quick-cancels', '3', '--failure-backoff-seconds', '900', '--max-failure-backoff-seconds', '3600',
           '--launch-log', str(d / 'launch.log'), '--monitor-log', str(d / 'monitor.log'), '--state-file', str(d / 'state.json'),
           '--stop-file', str(d / 'STOP'), '--pod-log-dir', str(d / 'pod-logs')] + markers + ['--'] + launch
    dr = subprocess.run(launch + ['--dry-run'], cwd=P.ROOT, capture_output=True, text=True)
    (out / d.name / 'dry-run.log').write_text(dr.stdout + dr.stderr)
    assert dr.returncode == 0 and 'dry-run: not launching ScaleTrain job' in dr.stdout + dr.stderr, dr.stdout[-500:] + dr.stderr[-500:]
    rec = {'doc': __doc__, 'group': g, 'batch': batch, 'k': K, 'eval_root': EVAL_S3, 'manifest_s3_uri': murl, 'manifest_sha256': digest,
           'n_tasks': len(tasks), 'runs': plan, 'launch_argv': launch, 'supervisor_argv': sup, 'prepared_at': G.now()}
    assert auth is None or not P.launched(d, plan_p), f'batch {batch} was launched while this plan was being prepared'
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
