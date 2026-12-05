"""On-policy distillation (OPD) recipe of the Qwen3 v2 TIS runs: job environment and supervised launch command.

Objective: sampled-token reverse KL as a policy gradient (A = -clip(k1, +-5), no task reward) on the IcePop bypass path:
no old-policy pass, w = sg(pi_train / pi_vLLM) from the training forward pass zeroed outside [0.5, 2.0], loss
-token_mean(w * A * log pi). One response per prompt, one update per step, LR 2e-6 with a 20-step warmup, packed fused training,
colocated TP-1 teacher. build() sets the schedule used for the TIS teachers: 32 prompts per step for a 1.7B student (64 for
0.6B), 250 steps, validation on val300 x16 every 5 steps; the early-stopping tracker stays on with patience 1000, so it never
stops the run and best_hf is the best-validation step. Students: 1.7B on 2 GPUs, 0.6B on 1 GPU.

The teacher's sweep (ROUNDS) fixes the S3 prefix of the OPD run and the code archive, and the archive carries the dataset pin:
r3 (bands hard / very_hard) -> qwen3-v2-icepop-624a699f (pin c958fae5); r4 (easy / extreme) -> qwen3-v2-icepop-4band-cc2cc50c
(pin 252cb245)."""
import json, subprocess

import plan_dirs as P

OUT = f'{P.S3}/qwen3-v2-icepop-20261109'
STUDENTS = {'0p6b': ('Qwen/Qwen3-0.6B-Base', 'da87bfb608c14b7cf20ba1ce41287e8de496c0cd', 1, '0.6B'),
            '1p7b': ('Qwen/Qwen3-1.7B-Base', 'ea980cb0a6c2ae4b936e82123acc929f1cec04c1', 2, '1.7B')}
TEACHER_UTIL = {'1p7b': '0.15', '4b': '0.20'}
TOKEN_BUDGET = {'0p6b': '32768', '1p7b': '32768'}   # packed per-GPU token budget next to a colocated teacher
BATCH = {'1p7b': '32', '0p6b': '64'}                # prompts per step by student
STEPS = 250
ROUNDS = {
    'r3': dict(out=P.s3_prefix('r3'), tag='20261115', job='q3ot3', short={'hard': 'h', 'very_hard': 'vh'},
               code=f'{P.S3}/code/qwen3-v2-icepop-624a699fe432722b4573838c91a7f5c41f3aeecd734b7dce7f3f85216ee47f2e.tar.gz'),
    'r4': dict(out=P.s3_prefix('r4'), tag='20261120', job='q3o4', short={'extreme': 'x', 'easy': 'e'},
               code=f'{P.S3}/code/qwen3-v2-icepop-4band-cc2cc50cf6690053f184bfbd8afbb79eb08bb5459bdafab589ef88c7548d7c3b.tar.gz'),
}


def opd_env(teacher_artifact, tsize, ssize, band, rid, total_steps=250, teacher_hf_uri=None):
    """Job environment of the base OPD recipe (64 prompts, val x4 with patience 10); build() overrides batch, validation and ids.
    teacher_hf_uri: explicit teacher HF export; default = the teacher run's best_hf."""
    model, rev, gpus, sname = STUDENTS[ssize]
    env = {
        'SCALE_CLUSTER': 'eks', 'NNODES': '1', 'GEMMA4_MODEL': model, 'GEMMA4_MODEL_REVISION': rev,
        'DIFFICULTY_DATASET_SOURCE': 'qwen3_30b_bands_v2', 'DIFFICULTY_DATASET': band, 'VALIDATION_REPEATS': '4', 'DATA_SEED': '42',
        'RUN_SLOT': rid, 'RUN_NAME_SUFFIX': 'opd64-icepop-r2-20261109', 'VERL_VLLM_PORT_BASE': '54000',
        'ONPOLICY_DISTILL_ENABLE': 'True', 'ONPOLICY_DISTILL_TEACHER_S3_URI': teacher_hf_uri or f'{teacher_artifact}/best_hf',
        'ONPOLICY_DISTILL_LOSS_MODE': 'k1', 'ONPOLICY_DISTILL_USE_POLICY_GRADIENT': 'True', 'ONPOLICY_DISTILL_USE_TASK_REWARDS': 'False',
        'ONPOLICY_DISTILL_LOSS_COEF': '1.0', 'ONPOLICY_DISTILL_LOSS_MAX_CLAMP': '5.0', 'ONPOLICY_DISTILL_LOG_PROB_MIN_CLAMP': 'null',
        'ONPOLICY_DISTILL_TOPK': '1', 'ONPOLICY_DISTILL_TEACHER_TP': '1', 'ONPOLICY_DISTILL_TEACHER_GPU_MEM_UTIL': TEACHER_UTIL[tsize],
        'ONPOLICY_DISTILL_TEACHER_SLEEP': 'True',
        # aligned IcePop path (same bypass loss as RL; OPD band [0.5, 2.0])
        'ROLLOUT_CORR_BYPASS': 'True', 'ROLLOUT_CORR_LOSS_TYPE': 'reinforce', 'ROLLOUT_IS_THRESHOLD': '0.5_2.0',
        'N_RESP_PER_PROMPT': '1', 'TRAIN_PROMPT_BSZ': '64', 'TRAIN_PROMPT_MINI_BSZ': '64', 'GEN_PROMPT_BSZ': '64',
        'ENABLE_FILTER_GROUPS': 'False', 'ENABLE_OVERLONG_BUFFER': 'False',
        'ACTOR_FSDP_SIZE': '-1', 'ACTOR_LR': '2e-6', 'ACTOR_LR_WARMUP_STEPS': '20',
        'EARLY_STOPPING_ENABLED': 'True', 'EARLY_STOPPING_METRIC': 'val-core/math/acc/mean@4', 'EARLY_STOPPING_MODE': 'max',
        'EARLY_STOPPING_PATIENCE': '10', 'EARLY_STOPPING_MIN_DELTA': '0.0', 'EARLY_STOPPING_MISS_TOLERANCE': '0.0',
        'EARLY_STOPPING_INCLUDE_INITIAL_VALIDATION': 'True', 'EARLY_STOPPING_EQUAL_RESETS_PATIENCE': 'True',
        'TOTAL_TRAINING_STEPS': str(total_steps), 'TOTAL_TRAIN_EPOCHS': '1000', 'TEST_FREQ': '5', 'SAVE_FREQ': '5',
        'VAL_BEFORE_TRAIN': 'True', 'VAL_N': '1',
        'HF_PUSH_ENABLE': 'False', 'HF_PUSH_REQUIRED': 'False', 'HF_PUSH_FREQ': '10', 'HF_PUSH_MAX_TO_KEEP': '8',
        'LOG_TRAIN_GENERATIONS': '100', 'LOG_VAL_GENERATIONS': '100', 'MAX_MODEL_LEN': '12288', 'MAX_PROMPT_LENGTH': '4096',
        'MAX_RESPONSE_LENGTH': '8192', 'ROLLOUT_ENFORCE_EAGER': 'False', 'ROUTER_REPLAY_MODE': 'disabled', 'ROUTER_Z_LOSS_COEF': '0.0',
        'SP_SIZE': '1', 'VLLM_DISABLE_COMPILE_CACHE': '0',
        # packed fused training (run_qwen3_v2_optimized_rl.sh) + OPD memory layout for the colocated teacher
        'QWEN_EXECUTION_MODE': 'packed_fused', 'QWEN_GRADIENT_CHECKPOINTING': 'True',
        'QWEN_TRAIN_TOKEN_BUDGET': TOKEN_BUDGET[ssize], 'QWEN_INFER_TOKEN_BUDGET': TOKEN_BUDGET[ssize],
        'GEN_TP': '1', 'FSDP_CPU_OFFLOAD_POLICY': 'False', 'OFFLOAD': 'False', 'VLLM_SLEEP_MODE': 'True',
        'MAX_PADDED_TOKENS_PER_MICROBATCH': TOKEN_BUDGET[ssize], 'MICRO_BATCH_SIZE_PER_GPU': '16',
        'INFER_MAX_PADDED_TOKENS_PER_MICROBATCH': TOKEN_BUDGET[ssize], 'INFER_MICRO_BATCH_SIZE_PER_GPU': '16',
        'ROLLOUT_GPU_MEMORY_UTILIZATION': '0.10', 'VLLM_KV_CACHE_MEMORY_BYTES': '8589934592',
        'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
        'MAX_ACTOR_CKPT_TO_KEEP': '2', 'ROLLING_CHECKPOINT_ENABLED': 'True', 'ROLLING_CHECKPOINT_FREQ': '5', 'ASYNC_CHECKPOINT_UPLOAD': 'False',
        'FULL_CHECKPOINT_S3_URI': f'{OUT}/checkpoints/{rid}', 'RUN_ARTIFACT_S3_URI': f'{OUT}/artifacts/{rid}',
        'PROJECT_NAME': 'DAPO', 'WANDB_ENTITY': 'rl-distill', 'WANDB_ORG': 'jwwei-carnegie-mellon-university-org',
        'WANDB_RUN_ID': rid + '-20261109', 'WANDB_RESUME': 'allow',
        'GEMMA4_VLLM_WHEEL_S3_URI': P.WHEEL, 'GEMMA4_VLLM_WHEEL_SHA256': P.WHEEL.split('/')[-2],
    }
    return env, gpus


def build(rnd, teacher, ssize, here, rid, teacher_hf_uri=None):
    """Dry-run the launch of OPD run `rid` from `teacher` (an RL run.json dict of sweep `rnd`) and write its record to
    <here>/opd-runs/<rid>/run.json. Returns the record: env, launch argv, supervisor argv, run dir."""
    from hydra.core.override_parser.overrides_parser import OverridesParser
    R = ROUNDS[rnd]
    tsize = teacher['id'].split('-')[1]; band = teacher['difficulty']; tmb = teacher['optimizer_response_batch']
    env, gpus = opd_env(teacher['artifact_s3_uri'], tsize, ssize, band, rid, STEPS, teacher_hf_uri)
    bs = BATCH[ssize]
    env.update(TRAIN_PROMPT_BSZ=bs, TRAIN_PROMPT_MINI_BSZ=bs, GEN_PROMPT_BSZ=bs, VALIDATION_REPEATS='16', TEST_FREQ='5',
               EARLY_STOPPING_METRIC='val-core/math/acc/mean@16', EARLY_STOPPING_PATIENCE='1000',
               RUN_NAME_SUFFIX=f'opd{bs}-tis-{rnd}-{R["tag"]}', WANDB_RUN_ID=f'{rid}-{R["tag"]}',
               FULL_CHECKPOINT_S3_URI=f'{R["out"]}/opd-checkpoints/{rid}', RUN_ARTIFACT_S3_URI=f'{R["out"]}/opd-artifacts/{rid}',
               EXP_NAME=(f'OPD IcePop bs{bs} | {tsize.replace("p", ".").upper()} RL TIS {rnd} v2 {band} mb{tmb} to '
                         f'Qwen3-{STUDENTS[ssize][3]} base | val x16 | seed 42'))
    for v in env.values():
        assert ',' not in v and '$' not in v, v
    OverridesParser.create().parse_overrides([f"trainer.experiment_name={env['EXP_NAME']}"])
    d = here / 'opd-runs' / rid
    launch = ['/usr/bin/python3', P.LAUNCHER, '--cluster', 'eks', '--n-instances', '1',
              '--gpus-per-instance', str(gpus), '--priority', 'high', '--team', 'egp', '--product', 'train.enterprise_rlvr',
              '--active-deadline-hours', '120', '--image', P.IMAGE, '--code-s3-uri', R['code'],
              '--run-file', 'run_qwen3_v2_optimized_rl.sh', '--job-name', f'{R["job"]}-{tsize}{R["short"][band]}{tmb}-{ssize}',
              '--dotenv', P.DOTENV, '--env-vars', ','.join(f'{k}={v}' for k, v in env.items()), '--allow-borrowing']
    sup = [P.SDK_PYTHON, P.SUPERVISOR,
           '--name', rid, '--relaunch-on-cancel', '--relaunch-on-failure', '--max-relaunches', '40',
           '--quick-cancel-seconds', '300', '--max-quick-cancels', '3', '--failure-backoff-seconds', '900', '--max-failure-backoff-seconds', '3600',
           '--launch-log', str(d / 'launch.log'), '--monitor-log', str(d / 'monitor.log'), '--state-file', str(d / 'state.json'),
           '--stop-file', str(d / 'STOP'), '--pod-log-dir', str(d / 'pod-logs'), '--completion-s3-uri', env['FULL_CHECKPOINT_S3_URI'],
           '--max-completion-step', str(STEPS), '--expected-completion-world-size', str(gpus),
           '--completion-best-hf-s3-uri', env['RUN_ARTIFACT_S3_URI'], '--'] + launch
    d.mkdir(parents=True, exist_ok=True)
    dr = subprocess.run(launch + ['--dry-run'], cwd=P.ROOT, capture_output=True, text=True)
    (d / 'dry-run.log').write_text(dr.stdout + dr.stderr)
    assert dr.returncode == 0 and 'dry-run: not launching ScaleTrain job' in dr.stdout + dr.stderr, rid
    run = {'id': rid, 'teacher_run': teacher['id'], 'teacher_s3_uri': env['ONPOLICY_DISTILL_TEACHER_S3_URI'],
           'student': STUDENTS[ssize][0], 'difficulty': band, 'prompt_batch': int(bs), 'gpus': gpus, 'allow_borrowing': True,
           'priority': 'high', 'env': env, 'code_s3_uri': R['code'], 'launch_argv': launch, 'supervisor_argv': sup, 'run_dir': str(d),
           'max_steps': STEPS, 'wandb_url': 'https://forge.coreweave.com/wandb/rl-distill/DAPO/runs/' + env['WANDB_RUN_ID']}
    (d / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    return run
