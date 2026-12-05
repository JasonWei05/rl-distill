"""Plan and launch the extreme seed reruns: data seeds 43 and 44 of the smallest group-16 extreme rungs (4B mb64, 1.7B mb128).

Each run copies the r4 seed-42 run of its cell (plan dir `r4`: same code archive, GPUs, borrowing (4B false / 1.7B true), 2000-step
cap, patience 30) and changes only DATA_SEED, the ids / S3 prefixes / W&B id and the names. The runs live in their own plan
directory (`seeds`), so the board's batch-size grid of seed-42 runs is unchanged. Writes runs/<id>/run.json and plan.json there;
refuses a checkpoint prefix that already has objects. Without --launch every launch is only dry-run. --launch needs
--authorization TEXT (who approved the launch and when), which is recorded in run.json. A run that is already launched is left as
it is; plan.json is not rewritten once every run is launched.
Usage: prepare_rl_extreme_seeds.py [--launch --authorization TEXT]"""
import json, os, subprocess, sys
from pathlib import Path

import plan_dirs as P

HERE = P.plan_dir('seeds')
ROOT = P.ROOT
R4 = P.plan_dir('r4')
OUT = P.s3_prefix('seeds')
TEMPLATES = ['q3-4b-v2tis-extreme-mb64-g16-s42', 'q3-1p7b-v2tis-extreme-mb128-g16-s42']
VARIANTS = {'s43': {'DATA_SEED': '43'}, 's44': {'DATA_SEED': '44'}}
now = P.now
def write(p, d): p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(d, indent=2) + '\n')


def make(src, var, s3):
    from hydra.core.override_parser.overrides_parser import OverridesParser
    sid = src['id']
    rid = sid.replace('-s42', '-' + var)
    d = HERE / 'runs' / rid
    if P.launched(d):
        print('already launched; not overwriting', rid)
        return json.loads((d / 'run.json').read_text())
    env = dict(src['env']); env.update(VARIANTS[var])
    env.update(FULL_CHECKPOINT_S3_URI=f'{OUT}/checkpoints/{rid}', RUN_ARTIFACT_S3_URI=f'{OUT}/artifacts/{rid}', RUN_SLOT=rid,
               WANDB_RUN_ID=rid + '-20261201', RUN_NAME_SUFFIX=src['env']['RUN_NAME_SUFFIX'] + f'-{var}',
               EXP_NAME=src['env']['EXP_NAME'].replace('| seed 42 |', f'| seed {var[1:]} |'))
    changed = sorted(k for k in env if env[k] != src['env'].get(k))
    assert set(changed) == {'FULL_CHECKPOINT_S3_URI', 'RUN_ARTIFACT_S3_URI', 'RUN_SLOT', 'WANDB_RUN_ID', 'RUN_NAME_SUFFIX', 'EXP_NAME'} | set(VARIANTS[var]), changed
    for v in env.values():
        assert ',' not in v and '$' not in v, v
    OverridesParser.create().parse_overrides([f"trainer.experiment_name={env['EXP_NAME']}"])
    la = list(src['launch_argv'])
    la[la.index('--job-name') + 1] = la[la.index('--job-name') + 1].replace('q3t4-', 'q3s4-') + var
    la[la.index('--env-vars') + 1] = ','.join(f'{k}={v}' for k, v in env.items())
    gpus = int(la[la.index('--gpus-per-instance') + 1])
    sup = list(src['supervisor_argv'][:src['supervisor_argv'].index('--') + 1])
    for flag, val in (('--name', rid), ('--launch-log', str(d / 'launch.log')), ('--monitor-log', str(d / 'monitor.log')),
                      ('--state-file', str(d / 'state.json')), ('--stop-file', str(d / 'STOP')), ('--pod-log-dir', str(d / 'pod-logs')),
                      ('--completion-s3-uri', env['FULL_CHECKPOINT_S3_URI']), ('--completion-best-hf-s3-uri', env['RUN_ARTIFACT_S3_URI'])):
        sup[sup.index(flag) + 1] = val
    sup += la
    d.mkdir(parents=True, exist_ok=True)
    dr = subprocess.run(la + ['--dry-run'], cwd=ROOT, capture_output=True, text=True)
    (d / 'dry-run.log').write_text(dr.stdout + dr.stderr)
    assert dr.returncode == 0 and 'dry-run: not launching ScaleTrain job' in dr.stdout + dr.stderr, rid
    b, p = env['FULL_CHECKPOINT_S3_URI'][5:].split('/', 1)
    assert not s3.list_objects_v2(Bucket=b, Prefix=p + '/', MaxKeys=1).get('Contents'), rid
    run = {k: src[k] for k in ('size', 'model', 'model_revision', 'total_response_batch', 'prompt_batch', 'responses_per_prompt',
                               'optimizer_minibatches_per_rollout_step', 'optimizer_response_batch', 'difficulty', 'max_steps', 'dataset_revision')}
    run.update(id=rid, seed=int(env['DATA_SEED']), lr=env['ACTOR_LR'], variant=var, status='PREPARED', template_run=sid, gpus=gpus,
               allow_borrowing='--allow-borrowing' in la, priority='high', env=env, code_s3_uri=src['code_s3_uri'],
               checkpoint_s3_uri=env['FULL_CHECKPOINT_S3_URI'], artifact_s3_uri=env['RUN_ARTIFACT_S3_URI'], wandb_run_id=env['WANDB_RUN_ID'],
               wandb_url='https://forge.coreweave.com/wandb/rl-distill/DAPO/runs/' + env['WANDB_RUN_ID'],
               objective=src['objective'], launch_argv=la, supervisor_argv=sup, state_path=os.path.relpath(d / 'state.json', ROOT))
    write(d / 'run.json', run)
    return run


def main():
    P.usage(__doc__)
    auth = P.launch_authorization()
    s3 = P.s3_client()
    runs = [make(json.loads((R4 / 'runs' / t / 'run.json').read_text()), v, s3) for t in TEMPLATES for v in VARIANTS]
    new = [r for r in runs if not P.launched(HERE / 'runs' / r['id'])]
    if not new:
        return
    write(HERE / 'plan.json', {'doc': __doc__, 'runs': runs, 'created_at': now()})
    for r in new:
        print(r['id'], r['gpus'], r['allow_borrowing'], r['max_steps'], r['seed'], r['lr'])
    if '--launch' in sys.argv:
        for r in new:
            d = ROOT / Path(r['state_path']).parent
            p = subprocess.Popen(r['supervisor_argv'], cwd=ROOT, stdout=open(d / 'supervisor.out', 'ab'), stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True, env=P.supervisor_env())
            r.update(status='SUPERVISOR_STARTED', supervisor_pid=p.pid, launched_at=now(), authorization=auth)
            write(d / 'run.json', r)
        write(HERE / 'plan.json', {'doc': __doc__, 'runs': runs, 'created_at': now(), 'launched_at': now()})
        print('launched', len(new))


if __name__ == '__main__':
    os.umask(0o077)
    main()
