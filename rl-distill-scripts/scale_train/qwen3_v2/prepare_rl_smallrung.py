"""Plan and launch the smallest group-16 rung: 4B mb16 and 1.7B mb32 on all four bands (8 runs).

One more 4x step down the batch ladder with the group size kept at 16, so the low-compute end of the RL frontier changes batch
size only: 4B mb16 = 2 prompts x 16 = 32 responses per rollout step in 2 minibatches of 16; 1.7B mb32 = 4 x 16 = 64 in 2 minibatches
of 32. Each run copies the smallest group-16 run of its cell (4B mb64 / 1.7B mb128; plan dir `r4` for easy / extreme, `r3` for
bands `hard` / `very_hard` = paper Medium / Hard): same code archive, dataset pin, GPUs, borrowing, LR, TIS objective, validation
and early-stopping patience. It changes only the prompt batch sizes, the ids / S3 prefixes / W&B id / names, and the step cap,
which is 2000 for every run (some 4B templates ran with 1000). Writes runs/<id>/run.json and plan.json into the `smallrung` plan
directory; refuses a checkpoint prefix that already has objects. Without --launch every launch is only dry-run. --launch needs
--authorization TEXT (who approved the launch and when), which is recorded in run.json. A run that is already launched is left as
it is; plan.json is not rewritten once every run is launched.
Usage: prepare_rl_smallrung.py [--launch --authorization TEXT]"""
import json, os, subprocess, sys
from pathlib import Path

import plan_dirs as P

HERE = P.plan_dir('smallrung')
ROOT = P.ROOT
OUT = P.s3_prefix('smallrung')
SRC = {'easy': 'r4', 'extreme': 'r4', 'hard': 'r3', 'very_hard': 'r3'}
CELLS = {'4b': (64, 16, {'TRAIN_PROMPT_BSZ': '2', 'TRAIN_PROMPT_MINI_BSZ': '1', 'GEN_PROMPT_BSZ': '2'}),
         '1p7b': (128, 32, {'TRAIN_PROMPT_BSZ': '4', 'TRAIN_PROMPT_MINI_BSZ': '2', 'GEN_PROMPT_BSZ': '4'})}
SHORT = {'easy': 'e', 'hard': 'm', 'very_hard': 'h', 'extreme': 'x'}
now = P.now
def write(p, d): p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(d, indent=2) + '\n')


def make(size, band, s3):
    from hydra.core.override_parser.overrides_parser import OverridesParser
    tmb, mb, bs = CELLS[size]
    src = json.loads((P.plan_dir(SRC[band]) / 'runs' / f'q3-{size}-v2tis-{band}-mb{tmb}-g16-s42' / 'run.json').read_text())
    rid = f'q3-{size}-v2tis-{band}-mb{mb}-g16-s42'
    d = HERE / 'runs' / rid
    if P.launched(d):
        print('already launched; not overwriting', rid)
        return json.loads((d / 'run.json').read_text())
    env = dict(src['env']); env.pop('EARLY_STOPPING_MIGRATE_PATIENCE_FROM', None)
    assert env['N_RESP_PER_PROMPT'] == '16' and int(env['TRAIN_PROMPT_BSZ']) == 2 * int(env['TRAIN_PROMPT_MINI_BSZ'])
    env.update(bs, TOTAL_TRAINING_STEPS='2000', FULL_CHECKPOINT_S3_URI=f'{OUT}/checkpoints/{rid}', RUN_ARTIFACT_S3_URI=f'{OUT}/artifacts/{rid}',
               RUN_SLOT=rid, WANDB_RUN_ID=rid + '-20261203', RUN_NAME_SUFFIX=src['env']['RUN_NAME_SUFFIX'].replace(f'mb{tmb}', f'mb{mb}') + '-smallrung',
               EXP_NAME=src['env']['EXP_NAME'].replace(f'minibatch {tmb}', f'minibatch {mb}').replace(f'rollout {2 * tmb}', f'rollout {2 * mb}'))
    assert f'minibatch {mb}' in env['EXP_NAME'], env['EXP_NAME']
    changed = sorted(k for k in env if env[k] != src['env'].get(k))
    assert set(changed) <= {'FULL_CHECKPOINT_S3_URI', 'RUN_ARTIFACT_S3_URI', 'RUN_SLOT', 'WANDB_RUN_ID', 'RUN_NAME_SUFFIX', 'EXP_NAME',
                            'TOTAL_TRAINING_STEPS'} | set(bs), changed
    for v in env.values():
        assert ',' not in v and '$' not in v, v
    OverridesParser.create().parse_overrides([f"trainer.experiment_name={env['EXP_NAME']}"])
    la = list(src['launch_argv'])
    la[la.index('--job-name') + 1] = f'q3sr-{size}{SHORT[band]}{mb}'
    la[la.index('--env-vars') + 1] = ','.join(f'{k}={v}' for k, v in env.items())
    gpus = int(la[la.index('--gpus-per-instance') + 1])
    sup = list(src['supervisor_argv'][:src['supervisor_argv'].index('--') + 1])
    for flag, val in (('--name', rid), ('--launch-log', str(d / 'launch.log')), ('--monitor-log', str(d / 'monitor.log')),
                      ('--state-file', str(d / 'state.json')), ('--stop-file', str(d / 'STOP')), ('--pod-log-dir', str(d / 'pod-logs')),
                      ('--completion-s3-uri', env['FULL_CHECKPOINT_S3_URI']), ('--completion-best-hf-s3-uri', env['RUN_ARTIFACT_S3_URI']),
                      ('--max-completion-step', '2000')):
        sup[sup.index(flag) + 1] = val
    sup += la
    assert not any(f'mb{tmb}-g16' in a for a in sup), rid
    d.mkdir(parents=True, exist_ok=True)
    dr = subprocess.run(la + ['--dry-run'], cwd=ROOT, capture_output=True, text=True)
    (d / 'dry-run.log').write_text(dr.stdout + dr.stderr)
    assert dr.returncode == 0 and 'dry-run: not launching ScaleTrain job' in dr.stdout + dr.stderr, rid
    b, p = env['FULL_CHECKPOINT_S3_URI'][5:].split('/', 1)
    assert not s3.list_objects_v2(Bucket=b, Prefix=p + '/', MaxKeys=1).get('Contents'), rid
    run = {k: src.get(k) for k in ('size', 'model', 'model_revision', 'responses_per_prompt', 'optimizer_minibatches_per_rollout_step', 'difficulty',
                               'dataset_revision', 'seed')}
    run.update(id=rid, prompt_batch=int(bs['TRAIN_PROMPT_BSZ']), total_response_batch=2 * mb, optimizer_response_batch=mb, max_steps=2000,
               status='PREPARED', template_run=src['id'], gpus=gpus, allow_borrowing='--allow-borrowing' in la, priority='high', env=env,
               code_s3_uri=src['code_s3_uri'], checkpoint_s3_uri=env['FULL_CHECKPOINT_S3_URI'], artifact_s3_uri=env['RUN_ARTIFACT_S3_URI'],
               wandb_run_id=env['WANDB_RUN_ID'], wandb_url='https://forge.coreweave.com/wandb/rl-distill/DAPO/runs/' + env['WANDB_RUN_ID'],
               objective=src.get('objective'), launch_argv=la, supervisor_argv=sup, state_path=os.path.relpath(d / 'state.json', ROOT))
    write(d / 'run.json', run)
    return run


def main():
    P.usage(__doc__)
    auth = P.launch_authorization()
    s3 = P.s3_client()
    runs = [make(size, band, s3) for size in CELLS for band in ('easy', 'hard', 'very_hard', 'extreme')]
    new = [r for r in runs if not P.launched(HERE / 'runs' / r['id'])]
    if not new:
        return
    write(HERE / 'plan.json', {'doc': __doc__, 'runs': runs, 'created_at': now()})
    for r in new:
        e = r['env']
        print(r['id'], 'gpus', r['gpus'], 'borrow', r['allow_borrowing'], 'bsz', e['TRAIN_PROMPT_BSZ'], e['TRAIN_PROMPT_MINI_BSZ'], 'pat', e['EARLY_STOPPING_PATIENCE'], 'code', r['code_s3_uri'][-20:])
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
