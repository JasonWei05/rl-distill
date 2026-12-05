"""Plan and launch Qwen3-8B-Base TIS RL on the v2 `extreme` band at minibatch 32 (run q3-8b-v2tis-extreme-mb32-g16-s42).

Copied from the 4B r4 run q3-4b-v2tis-extreme-mb64-g16-s42 (plan dir `r4`): same TIS objective, LR 1e-6 with a 20-step warmup,
group 16, 2 optimizer minibatches per rollout step, val300 x16 every 10 steps, early stopping on mean@16 with patience 30,
2000-step cap, seed 42, dataset pin 252cb245, packed_fused execution. Changes:
  * model Qwen/Qwen3-8B-Base @ 49e3418f (the repo's QWEN_SIZE=8b pin);
  * batch: 4 prompts x 16 = 64 responses per rollout step, 2 minibatches of 32 (4B mb64 = 8 prompts / minibatches of 64);
    on the FLOP-matched ladder 8B mb32 is the smallest rung (4B mb64, 1.7B mb128);
  * memory, execution only (the launcher's 8B-on-4-GPU layout): vLLM KV 16 GiB per engine (4B: 48 GiB), weight-sync bucket
    4096 MB, packed token budgets 32768 train / inference per GPU (4B: 65536);
  * VERL_FSDP2_WRAP_EMBED_LM_HEAD=0: keeps embed / lm_head in the root FSDP2 unit, as for the tied 4B / 1.7B models. The 8B
    lm_head is untied; as its own FSDP2 unit the fused Triton log-prob kernel read its weight as fp32 against bf16 hidden
    states and the run failed at step 0;
  * code archive = the r4 archive with Qwen3-8B-Base in the run-file allow-list and the RL run-file forwarding
    VERL_FSDP2_WRAP_EMBED_LM_HEAD to the Ray workers (default 1 = unchanged); nothing else differs.
4 GPUs, borrowing false. Writes runs/<id>/run.json into the `extreme_8b` plan directory. Without --launch the launch is only
dry-run. --launch needs --authorization TEXT (who approved the launch and when), which is recorded in run.json. A run that is
already launched is left as it is. Usage: prepare_rl_8b_extreme.py [--launch --authorization TEXT]"""
import json, os, subprocess, sys

import plan_dirs as P

HERE = P.plan_dir('extreme_8b')
ROOT = P.ROOT
TEMPLATE = P.plan_dir('r4') / 'runs/q3-4b-v2tis-extreme-mb64-g16-s42/run.json'
OUT = P.s3_prefix('extreme_8b')
CODE = f'{P.S3}/code/qwen3-v2-resume-fixed-wandb-sync-4band-8b-wrapembed-0cc63a4465c6320e330d3c0c89c0d28b5e66d93db6cf28bbf96b6ab62a7befd8.tar.gz'
RID = 'q3-8b-v2tis-extreme-mb32-g16-s42'
TAG = '20261203'
now = P.now


def main():
    from hydra.core.override_parser.overrides_parser import OverridesParser
    P.usage(__doc__)
    auth = P.launch_authorization()
    d = HERE / 'runs' / RID
    if P.launched(d):
        print('already launched; not overwriting', RID); return
    t = json.loads(TEMPLATE.read_text()); env = dict(t['env'])
    env.pop('EARLY_STOPPING_MIGRATE_PATIENCE_FROM', None)      # only for the 4B run's mid-run patience change
    env.update(GEMMA4_MODEL='Qwen/Qwen3-8B-Base', GEMMA4_MODEL_REVISION='49e3418fbbbca6ecbdf9608b4d22e5a407081db4',
               TRAIN_PROMPT_BSZ='4', TRAIN_PROMPT_MINI_BSZ='2', GEN_PROMPT_BSZ='4',
               VLLM_KV_CACHE_MEMORY_BYTES=str(16 * 2**30), UPDATE_WEIGHTS_BUCKET_MB='4096',
               QWEN_TRAIN_TOKEN_BUDGET='32768', QWEN_INFER_TOKEN_BUDGET='32768', VERL_FSDP2_WRAP_EMBED_LM_HEAD='0',
               RUN_SLOT=RID, WANDB_RUN_ID=f'{RID}-{TAG}', RUN_NAME_SUFFIX=f'v2-mb32-tis-8b-{TAG}',
               FULL_CHECKPOINT_S3_URI=f'{OUT}/checkpoints/{RID}', RUN_ARTIFACT_S3_URI=f'{OUT}/artifacts/{RID}',
               EXP_NAME='Qwen3-8B Base RL TIS | v2 extreme | minibatch 32 | rollout 64 | seed 42 | r4 packed')
    assert env['N_RESP_PER_PROMPT'] == '16' and env['DIFFICULTY_DATASET'] == 'extreme' and env['ACTOR_LR'] == '1e-6'
    assert env['TOTAL_TRAINING_STEPS'] == '2000' and env['EARLY_STOPPING_PATIENCE'] == '30' and env['DATA_SEED'] == '42'
    for v in env.values():
        assert ',' not in v and '$' not in v, v
    OverridesParser.create().parse_overrides([f"trainer.experiment_name={env['EXP_NAME']}"])
    d.mkdir(parents=True, exist_ok=True)
    la = list(t['launch_argv'])
    la[la.index('--code-s3-uri') + 1] = CODE
    la[la.index('--job-name') + 1] = 'q3t8-8b-x-m32'
    la[la.index('--gpus-per-instance') + 1] = '4'
    la[la.index('--env-vars') + 1] = ','.join(f'{k}={v}' for k, v in env.items())
    la = [a for a in la if a != '--allow-borrowing']
    i = t['supervisor_argv'].index('--')
    sup = [a.replace(str(TEMPLATE.parent), str(d)).replace(t['checkpoint_s3_uri'], env['FULL_CHECKPOINT_S3_URI'])
           .replace(t['artifact_s3_uri'], env['RUN_ARTIFACT_S3_URI']) for a in t['supervisor_argv'][:i]]
    sup[sup.index('--name') + 1] = RID
    sup += ['--'] + la
    assert all('q3-4b' not in a for a in sup), [a for a in sup if 'q3-4b' in a]
    dr = subprocess.run(la + ['--dry-run'], cwd=ROOT, capture_output=True, text=True)
    (d / 'dry-run.log').write_text(dr.stdout + dr.stderr)
    assert dr.returncode == 0 and 'dry-run: not launching ScaleTrain job' in dr.stdout + dr.stderr, (dr.stdout + dr.stderr)[-800:]
    run = {k: t[k] for k in ('seed', 'responses_per_prompt', 'optimizer_minibatches_per_rollout_step', 'difficulty', 'max_steps', 'priority', 'dataset_revision')}
    run.update(size='8b', model=env['GEMMA4_MODEL'], model_revision=env['GEMMA4_MODEL_REVISION'], prompt_batch=4, total_response_batch=64,
               optimizer_response_batch=32, id=RID, template_run=t['id'], gpus=4, allow_borrowing=False, code_s3_uri=CODE, env=env,
               checkpoint_s3_uri=env['FULL_CHECKPOINT_S3_URI'], artifact_s3_uri=env['RUN_ARTIFACT_S3_URI'], wandb_run_id=env['WANDB_RUN_ID'],
               wandb_url='https://forge.coreweave.com/wandb/rl-distill/DAPO/runs/' + env['WANDB_RUN_ID'], launch_argv=la, supervisor_argv=sup,
               state_path=os.path.relpath(d / 'state.json', ROOT), doc=__doc__)
    (d / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    print('DRY ok', RID, 'gpus 4 borrowing False')
    if '--launch' in sys.argv:
        p = subprocess.Popen(sup, cwd=ROOT, stdout=open(d / 'supervisor.out', 'ab'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True, env=P.supervisor_env())
        run.update(status='SUPERVISOR_STARTED', supervisor_pid=p.pid, launched_at=now(), authorization=auth)
        (d / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
        print('launched supervisor', p.pid)


if __name__ == '__main__':
    os.umask(0o077)
    main()
