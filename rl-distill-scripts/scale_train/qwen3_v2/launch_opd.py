"""OPD 4B -> Qwen3-1.7B base from the paper-rule teacher checkpoints.

Teachers = every rule checkpoint (rule.py) of the 12 group-16 seed-42 4B TIS runs (mb64/256/1024 x easy / medium / hard /
extreme): 42 teachers. Three of them already had an OPD run at 32 prompts/step from the identical checkpoint (EXISTING: medium
mb64 @550, hard mb256 @450, extreme mb256 @1050) and are skipped, which leaves 39 runs. Recipe: opd_recipe.build() with the
teacher sweep's code archive and dataset pin (r3 for bands hard / very_hard, r4 for easy / extreme), 32 prompts per step only,
teacher = global_step_<N>/actor/huggingface of the RL run. Pools alternate borrowing false / true from run to run.
Ids q3-opdr-4b-<band>-mb<M>-t<N>-to-1p7b. Run records go to <opd plan dir>/opd-runs/<id>/run.json; launched runs are appended to
opd_plan.json there, and a run already in that plan is skipped.
  --seed RUN_ID   teachers = the rule checkpoints of one finished extreme seed rerun of 4B mb64 (plan dir `seeds`);
                  ids q3-opdr-4b-extreme-mb64-<seed>-t<N>-to-1p7b
  --smallrung     teachers = the rule checkpoints of the four finished 4B mb16 runs (plan dir `smallrung`)
  --borrow        with --seed / --smallrung: all runs on the borrowing pool (default: borrowing false)
Without --launch every run is only dry-run. --launch needs --authorization TEXT (who approved the launch and when), which is
recorded in every run it starts. Usage: launch_opd.py [--seed RUN_ID | --smallrung] [--borrow] [--launch --authorization TEXT]"""
import json, os, subprocess, sys
from pathlib import Path

import opd_recipe
import plan_dirs as P
import rule
import run_board

HERE = P.plan_dir('opd')
PLAN = HERE / 'opd_plan.json'
SRC = {'hard': 'r3', 'very_hard': 'r3', 'easy': 'r4', 'extreme': 'r4'}
SHORT = {'easy': 'e', 'hard': 'm', 'very_hard': 'h', 'extreme': 'x'}
EXISTING = {('hard', 64, 550), ('very_hard', 256, 450), ('extreme', 256, 1050)}   # 1x OPD from an identical teacher already exists


def main():
    P.usage(__doc__)
    auth = P.launch_authorization()
    plan = json.loads(PLAN.read_text()) if PLAN.exists() else {'runs': [], 'recipe': __doc__}
    have = {r['id'] for r in plan['runs']}
    k = 0
    seed = sys.argv[sys.argv.index('--seed') + 1] if '--seed' in sys.argv else None
    if seed:
        SEEDS = P.plan_dir('seeds')
        assert json.loads((SEEDS / 'runs' / seed / 'state.json').read_text())['status'].startswith('COMPLETED'), seed
    smallrung = '--smallrung' in sys.argv
    if smallrung:
        SR = P.plan_dir('smallrung')
        runs = run_board.sweep_runs(SR)
        cells = [(f'q3-4b-v2tis-{band}-mb16-g16-s42', band, 0, 16, SR / 'runs') for band in ('hard', 'very_hard', 'easy', 'extreme')]
        for tid, *_ in cells:
            assert json.loads((SR / 'runs' / tid / 'state.json').read_text())['status'].startswith('COMPLETED'), tid
    elif seed:
        runs = run_board.sweep_runs(SEEDS)
        cells = [(seed, 'extreme', 0, 64, SEEDS / 'runs')]
    else:
        runs = run_board.sweep_runs(P.plan_dir('r3'), P.plan_dir('r4'))
        cells = \
            [(f'q3-4b-v2tis-{band}-mb{mb}-g16-s42', band, i, mb, P.plan_dir(SRC[band]) / 'runs') for band in ('hard', 'very_hard', 'easy', 'extreme')
             for i, mb in enumerate(rule.MBS['4b'])]
    for tid, band, i, mb, rdir in cells:
        val = dict(runs[tid]['val'])
        teacher = json.loads((rdir / tid / 'run.json').read_text())
        for step in rule.steps(val, i):
            if not seed and not smallrung and (band, mb, step) in EXISTING:
                continue
            borrow = ('--borrow' in sys.argv) if (seed or smallrung) else k % 2 == 1; k += 1
            rid = f'q3-opdr-4b-{band}-mb{mb}-{seed.rsplit("-", 1)[1]}-t{step}-to-1p7b' if seed else f'q3-opdr-4b-{band}-mb{mb}-t{step}-to-1p7b'
            if rid in have:
                print('SKIP exists', rid); continue
            hf = f"{teacher['checkpoint_s3_uri']}/global_step_{step}/actor/huggingface"   # existence checked by the rule x32 evals
            run = opd_recipe.build(SRC[band], teacher, '1p7b', HERE, rid=rid, teacher_hf_uri=hf)
            d, env = Path(run['run_dir']), run['env']
            env['WANDB_RUN_ID'] = f'{rid}-20261202'
            env['EXP_NAME'] = env['EXP_NAME'].replace(' | val x16', f' @{step} | val x16')
            assert env['ONPOLICY_DISTILL_TEACHER_S3_URI'] == hf and env['TRAIN_PROMPT_BSZ'] == '32' and env['RUN_SLOT'] == rid
            launch = [a for a in run['launch_argv'] if a != '--allow-borrowing'] + (['--allow-borrowing'] if borrow else [])
            launch[launch.index('--env-vars') + 1] = ','.join(f'{a}={b}' for a, b in env.items())
            launch[launch.index('--job-name') + 1] = f'q3or-{SHORT[band]}{mb}{seed.rsplit("-", 1)[1] if seed else ""}t{step}'
            sup = run['supervisor_argv'][:run['supervisor_argv'].index('--') + 1] + launch
            dr = subprocess.run(launch + ['--dry-run'], cwd=P.ROOT, capture_output=True, text=True)
            (d / 'dry-run.log').write_text(dr.stdout + dr.stderr)
            assert dr.returncode == 0 and 'dry-run: not launching ScaleTrain job' in dr.stdout + dr.stderr, rid
            run.update(env=env, launch_argv=launch, supervisor_argv=sup, allow_borrowing=borrow,
                       wandb_url='https://forge.coreweave.com/wandb/rl-distill/DAPO/runs/' + env['WANDB_RUN_ID'],
                       teacher_best_score=float(val[step]), teacher_best_step=step, teacher_checkpoint=step,
                       teacher_rule_optimal=step == rule.steps(val, i)[-1])
            (d / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
            if '--launch' not in sys.argv:
                print('DRY', rid, 'borrow', borrow, 'code', run['code_s3_uri'].rsplit('/', 1)[1][:30]); continue
            p = subprocess.Popen(sup, cwd=P.ROOT, stdout=open(d / 'supervisor.out', 'ab'), stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True, env=P.supervisor_env())
            run.update(status='SUPERVISOR_STARTED', supervisor_pid=p.pid, launched_at=P.now(), authorization=auth)
            (d / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
            plan['runs'].append(run); have.add(rid)
            PLAN.write_text(json.dumps(plan, indent=2) + '\n')
            print('LAUNCHED', rid, 'borrow', borrow, 'pid', p.pid)


if __name__ == '__main__':
    os.umask(0o077)
    main()
