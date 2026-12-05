"""Qwen3 v2 TIS plan builders, watchers and pool switches (rl-distill-scripts/scale_train/qwen3_v2) on a synthetic plan-directory
tree. Launch commands, S3, the Hub and the run board are fakes: nothing is submitted and no service is contacted.

One scenario runs every tool in pipeline order (RL plans, rule x32 evals, rule-teacher OPD, OPD student evals, pool switches,
watchers); the named tests below it check what each tool did, and the single cases after them check refusals and dry passes."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import types

import pytest

REPO = Path(__file__).resolve().parents[2]
V2 = REPO / 'rl-distill-scripts/scale_train/qwen3_v2'
S3 = 's3://scale-ml/genai/rl-distill'
SDK = '/home/x/.local/pipx/venvs/scaletrain-cli/bin/python'
R3, R4 = 'qwen3-v2-tis-r3-20261112', 'qwen3-v2-tis-r4-20261120'
SEEDS, SMALL, X8B = 'qwen3-v2-tis-r4-extreme-seeds-20261201', 'qwen3-v2-tis-smallrung-20261203', 'qwen3-v2-tis-8b-extreme-20261203'
RULE, OPD, OPDEV = 'qwen3-v2-tis-pareto-eval32-20261201', 'qwen3-v2-tis-opdrule-20261202', 'qwen3-v2-tis-opdrule-eval32-20261202'
TOP5 = {'r3': 'qwen3-v2-tis-r3-eval32-topk-20261118', 'r4': 'qwen3-v2-tis-r4-eval32-topk-20261120'}
WRAPPER = 'qwen3-4b-prime-student-opd-20261105/supervise_with_proxy.py'
PIN_R3, PIN_R4 = 'c958fae5adcca989ce6e6eefbe033dc89b2ee12d', '252cb24579c9c9b385a150e32b4b0ce5998531cb'
PIN_BANDS = {PIN_R3: ('easy', 'medium', 'hard', 'very_hard'), PIN_R4: ('easy', 'medium', 'hard', 'extreme')}
ICEPOP_R3 = f'{S3}/code/qwen3-v2-icepop-624a699fe432722b4573838c91a7f5c41f3aeecd734b7dce7f3f85216ee47f2e.tar.gz'
ICEPOP_R4 = f'{S3}/code/qwen3-v2-icepop-4band-cc2cc50cf6690053f184bfbd8afbb79eb08bb5459bdafab589ef88c7548d7c3b.tar.gz'

# scripts the watchers start, by file name
STAGES = {'prepare_rule.py': 'prepare_rule', 'prepare_opd_evals.py': 'prepare_opd_evals', 'launch_opd.py': 'launch_opd'}
LOCAL_MODULES = sorted(p.stem for p in V2.glob('*.py'))
TIME = re.compile(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?\+00:00|\d{8}T\d{6}Z')
SDK_PATH = re.compile(r'/\S*/\.local/pipx/venvs/scaletrain-cli/bin/python')

MODELS = {'4b': ('Qwen/Qwen3-4B-Base', '4B'), '1p7b': ('Qwen/Qwen3-1.7B-Base', '1.7B')}
MBS = {'4b': (64, 256, 1024), '1p7b': (128, 512, 2048)}
PLAN_OF = {'hard': R3, 'very_hard': R3, 'easy': R4, 'extreme': R4}
LETTER = {'easy': 'e', 'hard': 'm', 'very_hard': 'h', 'extreme': 'x'}
# best-validation step of every seed-42 sweep run, by batch-size rank
PEAK = {('4b', 'hard'): (550, 300, 150), ('4b', 'very_hard'): (800, 450, 200), ('4b', 'easy'): (100, 250, 50),
        ('4b', 'extreme'): (1650, 1050, 400), ('1p7b', 'hard'): (350, 200, 100), ('1p7b', 'very_hard'): (600, 400, 250),
        ('1p7b', 'easy'): (150, 100, 200), ('1p7b', 'extreme'): (900, 500, 300)}
S43, S44 = 'q3-4b-v2tis-extreme-mb64-g16-s43', 'q3-4b-v2tis-extreme-mb64-g16-s44'
S43_17, S44_17 = 'q3-1p7b-v2tis-extreme-mb128-g16-s43', 'q3-1p7b-v2tis-extreme-mb128-g16-s44'
X8B_RUN = 'q3-8b-v2tis-extreme-mb32-g16-s42'

PLANNERS = ('prepare_rl_extreme_seeds', 'prepare_rl_smallrung', 'prepare_rl_8b_extreme', 'prepare_rule', 'launch_opd', 'prepare_opd_evals')
WATCHERS = ('watch_extra', 'watch_opd_evals', 'seed_pipeline')
SWITCHES = ('switch_pool', 'eval_switch')
AUTHORIZATION, WATCHER_AUTHORIZATION = 'scenario: these launches are approved', 'scenario: the watchers may launch'
GO = ('--launch', '--authorization', AUTHORIZATION)   # the scenario's planner and switch launches
WATCH = ('--launch', '--authorization', WATCHER_AUTHORIZATION)
LAUNCH = ('--launch', '--authorization', 'single case')

# One training step as a pod-log line: 4 groups of 16 responses, prompt 100 tokens, response 400, 3 groups with mixed rewards.
# STEP_FLOPS is that step by hand: 1.7B in test_rl_distill_run_board_flops.py, 4B in test_rl_distill_run_board_x32.py, and
# 8B (Nb, N, A of test_rl_distill_run_board_flops.py) = 4 * 1,392,102,604,800 (prefill per group)
# + 64 * 6,125,256,704,000 (decode per response) + 144 * 7,517,359,308,800 (3 training forwards of 48 responses).
POD_LOG_LINE = ('step:{step} - response_length/mean:400.0 - prompt_length/mean:100.0 - train/reward_group/total/count:4.0'
                ' - train/reward_group/mixed/count:3.0 - train/num_responses_all_generated:64.0 - val-core/math/acc/mean@16:{val}\n')
STEP_FLOPS = {'1p7b': 333_892_891_443_200, '4b': 792_010_686_464_000, '8b': 1_480_084_579_942_400}


def load(path, name=None):
    spec = importlib.util.spec_from_file_location(name or Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MANIFEST = load(REPO / 'rl-distill-scripts/scale_train/qwen3_eval_manifest.py')
RULE_MODULE = load(V2 / 'rule.py', 'qwen3_v2_rule')


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n')


def read(path):
    return json.loads(Path(path).read_text())


def curve(rid, peak, every=10, tail=300):
    """Validation every `every` steps: a tent with its top at `peak`, plus an id-dependent ripple far below one step of slope."""
    h = int(hashlib.sha256(rid.encode()).hexdigest(), 16)
    return [[s, round(0.5 - abs(s - peak) / 4000 + (h >> (s // every) % 200 & 7) / 1e5, 6)] for s in range(0, peak + tail + 1, every)]


def opd_curve(rid):
    """Validation every 5 steps to 250 on a 16-level grid, so several steps tie."""
    h = int(hashlib.sha256(rid.encode()).hexdigest(), 16)
    return [[s, round(0.30 + (h >> (s // 5) & 15) / 100, 2)] for s in range(0, 251, 5)]


def rl_run(root, size, band, rank):
    """run.json + state.json of one finished seed-42 sweep run, with the fields and argv layout the planners copy from."""
    plan, mb, (model, label) = PLAN_OF[band], MBS[size][rank], MODELS[size]
    rid = f'q3-{size}-v2tis-{band}-mb{mb}-g16-s42'
    d, out = root / '.scale_train_supervisors' / plan / 'runs' / rid, f'{S3}/{plan}'
    gpus, borrow = ('8', False) if size == '4b' else ('4', True)
    env = {'SCALE_CLUSTER': 'eks', 'GEMMA4_MODEL': model, 'GEMMA4_MODEL_REVISION': 'f' * 40, 'DIFFICULTY_DATASET': band, 'DATA_SEED': '42',
           'N_RESP_PER_PROMPT': '16', 'TRAIN_PROMPT_BSZ': str(mb // 8), 'TRAIN_PROMPT_MINI_BSZ': str(mb // 16), 'GEN_PROMPT_BSZ': str(mb // 8),
           'ACTOR_LR': '1e-6', 'TOTAL_TRAINING_STEPS': '2000', 'EARLY_STOPPING_PATIENCE': '30',
           'VLLM_KV_CACHE_MEMORY_BYTES': str(48 * 2**30), 'QWEN_TRAIN_TOKEN_BUDGET': '65536', 'QWEN_INFER_TOKEN_BUDGET': '65536',
           'RUN_SLOT': rid, 'WANDB_RUN_ID': f'{rid}-20261120', 'RUN_NAME_SUFFIX': f'v2-mb{mb}-tis-20261120',
           'EXP_NAME': f'Qwen3-{label} Base RL TIS | v2 {band} | minibatch {mb} | rollout {2 * mb} | seed 42 | r4 packed',
           'FULL_CHECKPOINT_S3_URI': f'{out}/checkpoints/{rid}', 'RUN_ARTIFACT_S3_URI': f'{out}/artifacts/{rid}'}
    if size == '4b':
        env['EARLY_STOPPING_MIGRATE_PATIENCE_FROM'] = '15'
    launch = ['/usr/bin/python3', str(root / 'rl-distill-scripts/scale_train/launch_st_job.py'), '--cluster', 'eks', '--gpus-per-instance', gpus,
              '--code-s3-uri', f'{S3}/code/rl-{plan}.tar.gz', '--run-file', 'run_qwen3_v2_optimized_rl.sh',
              '--job-name', f'q3t4-{size}-{LETTER[band]}-m{mb}', '--dotenv', str(root / '.env'),
              '--env-vars', ','.join(f'{k}={v}' for k, v in env.items())] + ['--allow-borrowing'] * borrow
    sup = [SDK, str(root / '.scale_train_supervisors' / WRAPPER), '--name', rid, '--relaunch-on-cancel', '--launch-log', str(d / 'launch.log'),
           '--monitor-log', str(d / 'monitor.log'), '--state-file', str(d / 'state.json'), '--stop-file', str(d / 'STOP'),
           '--pod-log-dir', str(d / 'pod-logs'), '--completion-s3-uri', env['FULL_CHECKPOINT_S3_URI'],
           '--max-completion-step', '1000' if size == '4b' else '2000', '--expected-completion-world-size', gpus,
           '--completion-best-hf-s3-uri', env['RUN_ARTIFACT_S3_URI'], '--'] + launch
    write(d / 'run.json', dict(
        id=rid, size=size, model=model, model_revision='f' * 40, difficulty=band, seed=42, priority='high', objective='tis',
        dataset_revision=PIN_R3 if plan == R3 else PIN_R4, responses_per_prompt=16, prompt_batch=mb // 8, total_response_batch=2 * mb,
        optimizer_response_batch=mb, optimizer_minibatches_per_rollout_step=2, max_steps=2000, gpus=int(gpus), allow_borrowing=borrow,
        code_s3_uri=f'{S3}/code/rl-{plan}.tar.gz', checkpoint_s3_uri=env['FULL_CHECKPOINT_S3_URI'],
        artifact_s3_uri=env['RUN_ARTIFACT_S3_URI'], env=env, launch_argv=launch, supervisor_argv=sup))
    write(d / 'state.json', {'status': 'COMPLETED_RECEIPTS', 'job_id': f'job-{rid}'})
    return rid


class FakeS3:
    """Object keys only. Every checkpoint export exists; listings and other head_object calls see `keys`."""

    class exceptions:
        class ClientError(Exception):
            pass

    def __init__(self, keys):
        self.keys, self.puts = set(keys), []

    def head_object(self, Bucket, Key):
        if not (Key.endswith('/model.safetensors') or Key in self.keys):
            raise self.exceptions.ClientError(Key)

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=1000):
        found = sorted(k for k in self.keys if k.startswith(Prefix))[:MaxKeys]
        return {'Contents': [{'Key': k} for k in found]} if found else {}

    def get_paginator(self, name):
        assert name == 'list_objects_v2'
        return types.SimpleNamespace(paginate=lambda Bucket, Prefix: [self.list_objects_v2(Bucket, Prefix)])

    def put_object(self, Bucket, Key, Body, **kwargs):
        self.keys.add(Key)
        self.puts.append({'bucket': Bucket, 'key': Key, 'sha256': hashlib.sha256(Body).hexdigest(), **kwargs})


class World:
    """One synthetic checkout: the plan directories under <root>/.scale_train_supervisors and fakes for everything outside
    them. The tools read curves through a stub of qwen3_v2/run_board.py; with `real_board` they go through the real one and
    rl-distill-scripts/analysis/run_board, from pod logs that hold the same curves."""

    def __init__(self, root, real_board=False):
        self.root, self.sup, self.real_board = Path(root), Path(root) / '.scale_train_supervisors', real_board
        self.commands, self.raw_commands, self.supervisors, self.stdout, self.profiles = [], [], [], [], []
        self.stops, self.slept, self.board_loads = [], 0, []
        self.s3 = FakeS3([   # x32 grades that exist before the scenario: two under the old top-5 roots, one under the rule root
            f'genai/rl-distill/{TOP5["r3"]}/q3-4b-v2tis-hard-mb64-g16-s42-s550/hard/grades.json',
            f'genai/rl-distill/{TOP5["r4"]}/q3-4b-v2tis-extreme-mb256-g16-s42-s1050/extreme/grades.json',
            f'genai/rl-distill/{RULE}/q3-4b-v2tis-easy-mb64-g16-s42-s100/easy/grades.json'])
        for (size, band), peaks in PEAK.items():
            for rank, peak in enumerate(peaks):
                self.curve(PLAN_OF[band], rl_run(self.root, size, band, rank), peak)
        for name in (SEEDS, SMALL, X8B, RULE, OPD, OPDEV):
            (self.sup / name).mkdir()
        (self.root / 'tmp').mkdir()   # where a dry run of an eval planner makes its temporary directory
        candidate = lambda root, rid, band, step, v: {'step': step, 'validation': v, 'name': f'{rid}-s{step}',  # noqa: E731
                                                      'summary_uri': f'{root}/{rid}-s{step}/{band}/summary.json'}
        old = {'r3': [('q3-4b-v2tis-hard-mb64-g16-s42', 'rl', 'hard', [(550, 0.5), (400, 0.46)]),
                      ('q3-opdt3-4b-hard-mb64-to-1p7b-s42', 'opd', 'hard', [(100, 0.31), (105, 0.33), (150, 0.33), (200, 0.32), (250, 0.30)]),
                      ('q3-opdt3-4b-very_hard-mb256-to-1p7b-s42', 'opd', 'very_hard', [(50, 0.2), (60, 0.2), (70, 0.2), (80, 0.2), (90, 0.1)])],
               'r4': [('q3-4b-v2tis-extreme-mb256-g16-s42', 'rl', 'extreme', [(1050, 0.5)]),
                      ('q3-opdt3-4b-extreme-mb256-to-1p7b-s42-s42t1050', 'opd', 'extreme', [(5, 0.1), (10, 0.4), (15, 0.3), (20, 0.2), (25, 0.5)])]}
        for group, runs in old.items():   # the earlier top-5 x32 eval plans whose summaries are reused
            root = f'{S3}/{TOP5[group]}'
            write(self.sup / TOP5[group] / 'plan-b1.json', {'eval_root': root, 'launched_at': '2026-11-20T00:00:00+00:00', 'runs': [
                {'run_id': rid, 'kind': kind, 'band': band, 'candidates': [candidate(root, rid, band, s, v) for s, v in cs]}
                for rid, kind, band, cs in runs]})

    # --- tree edits that stand for what jobs and supervisors do between steps
    def curve(self, plan, rid, peak):
        p, points = self.sup / plan / 'curves.json', curve(rid, peak) if peak else opd_curve(rid)
        write(p, (read(p) if p.exists() else {}) | {rid: points})
        if self.real_board:
            log = self.sup / plan / ('runs' if peak else 'opd-runs') / rid / 'pod-logs/pod.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(''.join(POD_LOG_LINE.format(step=step, val=val) for step, val in points))

    def state(self, run_dir, status, **extra):
        write(Path(run_dir) / 'state.json', {'status': status, **extra})

    def finish(self, plan, rid, peak):
        self.state(self.sup / plan / 'runs' / rid, 'COMPLETED_RECEIPTS', job_id=f'job-{rid}')
        self.curve(plan, rid, peak)

    def finish_opd(self, rid):
        self.state(self.sup / OPD / 'opd-runs' / rid, 'COMPLETED_RECEIPTS', job_id=f'job-{rid}')
        self.curve(OPD, rid, None)

    # --- fakes
    def inside(self, cwd):
        return None if cwd is None else str(cwd) if str(cwd).startswith(str(self.root)) else '<root>'

    def run(self, argv, cwd=None, capture_output=False, text=False):
        argv = [str(a) for a in argv]
        script = Path(argv[1]).name if len(argv) > 1 else ''
        self.raw_commands.append((argv, cwd))
        if script in STAGES:   # a watcher starting one of the tools
            self.commands.append({'argv': [argv[0], STAGES[script]] + argv[2:]})
            return subprocess.CompletedProcess(argv, 0, f'{STAGES[script]} not run\n', '')
        self.commands.append({'argv': argv, 'cwd': self.inside(cwd)})
        if script == 'launch_st_job.py' and argv[-1] == '--dry-run':
            return subprocess.CompletedProcess(argv, 0, 'dry-run: not launching ScaleTrain job\n', '')
        if script == 'qwen3_eval_manifest.py':   # the tracked validator, in process
            return subprocess.CompletedProcess(argv, 0, '\n'.join(MANIFEST.load_tasks(Path(argv[2]), argv[4])) + '\n', '')
        if argv[:3] == ['scale-train', 'cancel', 'job']:
            return subprocess.CompletedProcess(argv, 0, 'Result: True\n', '')
        raise AssertionError(f'unexpected command: {argv}')

    def popen(self, argv, cwd, stdout, stderr, stdin, start_new_session, env):
        stdout.close()
        self.supervisors.append({
            'argv': list(argv), 'cwd': self.inside(cwd), 'log': stdout.name, 'detached': start_new_session,
            'stdio': [stdin == subprocess.DEVNULL, stderr == subprocess.STDOUT],
            'aws': [env.get('AWS_PROFILE'), env.get('AWS_DEFAULT_REGION'), env.get('AWS_REGION')],
            'inherits': all(env.get(k) == v for k, v in os.environ.items() if not k.startswith('AWS_'))})
        return types.SimpleNamespace(pid=4000 + len(self.supervisors))

    def hub(self, repo, filename, repo_type, revision):
        assert (repo, filename, repo_type) == ('JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2', 'manifest.json', 'dataset')
        write(self.root / 'hub' / revision / 'manifest.json', {'files': {
            band: {'validation': {'sha256': hashlib.sha256(f'{revision}/{band}'.encode()).hexdigest()}} for band in PIN_BANDS[revision]}})
        return str(self.root / 'hub' / revision / 'manifest.json')

    def boto3(self):
        def session(profile_name=None):
            self.profiles.append(profile_name)
            return types.SimpleNamespace(client=lambda service, **kwargs: self.s3)
        module = types.ModuleType('boto3')
        module.Session = session
        return module

    def board_stub(self):
        """Stand-in for qwen3_v2/run_board.py: validation curves from <plan dir>/curves.json, status from state.json, and
        mb * 1e9 FLOPs per step. Each sweep_runs call is recorded in board_loads."""
        def val(plan_dir, rid):
            p = plan_dir / 'curves.json'
            return [(s, v) for s, v in read(p).get(rid, [])] if p.exists() else []

        def status(run_dir):
            return read(run_dir / 'state.json')['status'] if (run_dir / 'state.json').exists() else 'NOT_SUBMITTED'

        def sweep_runs(*plan_dirs):
            self.board_loads.append([d.name for d in plan_dirs])
            out = {}
            for d in plan_dirs:
                for run in sorted((d / 'runs').iterdir()):
                    mb, points = int(run.name.split('-mb')[1].split('-')[0]), val(d, run.name)
                    out[run.name] = dict(id=run.name, status=status(run), val=points, cum={s: s * mb * 1e9 for s, _ in points})
            return out

        def opd_runs(opd_dir):
            return {r['id']: dict(id=r['id'], band=r['difficulty'], status=status(Path(r['run_dir'])), val=val(opd_dir, r['id']))
                    for r in read(opd_dir / 'opd_plan.json')['runs']}
        module = types.ModuleType('run_board')
        module.sweep_runs, module.opd_runs = sweep_runs, opd_runs
        return module

    def kill(self, pid, signal):
        raise ProcessLookupError(pid)

    def sleep(self, seconds):
        self.slept += 1
        assert self.stops or self.slept < 100, 'a tool kept sleeping in a loop the test gave no stop file for'
        for stop in self.stops:   # a watcher loop sleeps after its pass: end the loop there
            stop.touch()

    @contextlib.contextmanager
    def patched(self):
        import huggingface_hub
        with pytest.MonkeyPatch.context() as mp:
            for key in [k for k in os.environ if k.startswith('QWEN3_V2_')]:
                mp.delenv(key)
            mp.setenv('QWEN3_V2_REPO_ROOT', str(self.root))
            mp.setenv('QWEN3_V2_SDK_PYTHON', SDK)
            mp.setenv('QWEN3_V2_SUPERVISOR', str(self.sup / WRAPPER))   # the entry point the template runs' commands name
            mp.setenv('QWEN3_V2_BOARD_CACHE_DIR', str(self.root / 'board-cache'))
            mp.setenv('AWS_PROFILE', 'not-for-supervisors')
            mp.setitem(sys.modules, 'boto3', self.boto3())
            mp.setattr(subprocess, 'run', self.run)
            mp.setattr(subprocess, 'Popen', self.popen)
            mp.setattr(huggingface_hub, 'hf_hub_download', self.hub)
            mp.setattr(os, 'kill', self.kill)
            mp.setattr(time, 'sleep', self.sleep)
            mp.setattr(tempfile, 'tempdir', str(self.root / 'tmp'))
            mp.setattr(sys, 'dont_write_bytecode', True)
            yield self

    def step(self, tool, *argv, stop=None):
        """Run one tool as `python <tool>.py <argv>` and return its stdout (also kept in self.stdout when the tool raises).
        `stop`: the STOP file that ends a watcher loop."""
        path = V2 / f'{tool}.py'
        out, mask, saved = io.StringIO(), os.umask(0o022), (list(sys.path), list(sys.argv))
        self.stops, self.slept, self.board_loads = [stop] if stop else [], 0, []
        try:
            for name in LOCAL_MODULES:
                sys.modules.pop(name, None)
            if not self.real_board:
                sys.modules['run_board'] = self.board_stub()
            sys.path.insert(0, str(path.parent))
            sys.argv = [str(path), *argv]
            with contextlib.redirect_stdout(out):
                runpy.run_path(str(path), run_name='__main__')
        finally:
            os.umask(mask)
            sys.path[:], sys.argv[:] = saved
            for name in LOCAL_MODULES:
                sys.modules.pop(name, None)
            if stop:
                stop.unlink(missing_ok=True)
            self.stdout.append(out.getvalue())
        return out.getvalue()

    def norm(self, x):
        """Drop what differs from run to run: the tree root, timestamps, the SDK interpreter path, and the tools' docstrings
        recorded as `doc` / `recipe`."""
        if isinstance(x, dict):
            return {self.norm(k): self.norm(v) for k, v in x.items() if k not in ('doc', 'recipe')}
        if isinstance(x, (list, tuple)):
            return [self.norm(v) for v in x]
        if isinstance(x, str):
            return SDK_PATH.sub('<sdk>', TIME.sub('<time>', x.replace(str(self.root), '<root>')))
        return x

    def snapshot(self):
        """The plan directories, everything the fakes recorded so far, and the run-board loads of the last step."""
        files = {}
        for p in sorted(self.sup.rglob('*')):
            if p.is_file():
                files[p.relative_to(self.sup).as_posix()] = read(p) if p.suffix == '.json' else p.read_text()
        return self.norm({'files': files, 'commands': self.commands, 'supervisors': self.supervisors, 's3': self.s3.puts,
                          'stdout': self.stdout, 'board_loads': self.board_loads})


def dry_dir(out):
    """The temporary directory a dry run of an eval planner printed."""
    return Path(re.search(r'^dry run: plan files are written to (.+)$', out, re.M).group(1))


def opd_ids(w, mark=''):
    return [r['id'] for r in read(w.sup / OPD / 'opd_plan.json')['runs'] if mark in r['id']]


def play(w):
    """Every tool in pipeline order -> {step name: snapshot after it}."""
    shots = {}

    def step(name, tool, *argv, **kwargs):
        w.step(tool, *argv, **kwargs)
        shots[name] = w.snapshot()

    # RL plans
    step('seeds dry', 'prepare_rl_extreme_seeds')
    step('seeds launch', 'prepare_rl_extreme_seeds', *GO)
    step('smallrung launch', 'prepare_rl_smallrung', *GO)
    step('8b launch', 'prepare_rl_8b_extreme', *GO)
    w.finish(SEEDS, S43, 1150)
    w.finish(SEEDS, S43_17, 700)
    w.state(w.sup / SEEDS / 'runs' / S44, 'RUNNING', job_id='job-s44')
    w.state(w.sup / SEEDS / 'runs' / S44_17, 'QUEUED', job_id='job-s44-17')
    for band, peak in (('easy', 100), ('hard', 350), ('very_hard', 200), ('extreme', 900)):
        w.finish(SMALL, f'q3-4b-v2tis-{band}-mb16-g16-s42', peak)
        w.state(w.sup / SMALL / 'runs' / f'q3-1p7b-v2tis-{band}-mb32-g16-s42', 'RUNNING', job_id=f'job-sr-{band}')
    w.finish(SMALL, 'q3-1p7b-v2tis-hard-mb32-g16-s42', 250)
    w.state(w.sup / X8B / 'runs' / X8B_RUN, 'RUNNING', job_id='job-8b')

    # x32 evals of the rule checkpoints
    step('rule r4 dry', 'prepare_rule', '--group', 'r4')
    step('rule r4 launch', 'prepare_rule', '--group', 'r4', *GO)
    step('rule r4 again', 'prepare_rule', '--group', 'r4')   # a launched plan is left as it is
    step('rule r3 launch', 'prepare_rule', '--group', 'r3', *GO, '--borrow')
    step('rule seeds', 'prepare_rule', '--group', 'seeds', '--only', S43, '--tag', 'rule-seeds-4b-s43', *GO, '--borrow')
    w.s3.keys |= {f'genai/rl-distill/{RULE}/{S43_17}-s{s}/extreme/grades.json' for s in (100, 200, 400, 700)}
    step('rule seeds all reused', 'prepare_rule', '--group', 'seeds', '--only', S43_17, '--tag', 'rule-seeds-1p7b-s43', *GO)
    extra = 'q3-4b-v2tis-hard-mb16-g16-s42'
    step('rule extra', 'prepare_rule', '--group', 'extra', '--run-dir', str(w.sup / SMALL), '--only', extra, '--tag', f'rule-extra-{extra}',
         *GO, '--borrow')

    # OPD from the rule teachers
    step('opd dry', 'launch_opd')
    step('opd launch', 'launch_opd', *GO)
    step('opd seed', 'launch_opd', '--seed', S43, *GO, '--borrow')
    step('opd smallrung', 'launch_opd', '--smallrung', *GO)
    step('opd again', 'launch_opd', *GO)   # every run is in the plan already
    seed_opd = opd_ids(w, '-s43-t')
    for i, rid in enumerate(r for r in opd_ids(w) if r not in seed_opd):
        if i % 3 == 0:
            w.finish_opd(rid)
        else:
            w.state(w.sup / OPD / 'opd-runs' / rid, 'RUNNING' if i % 3 == 1 else 'QUEUED', job_id=f'job-{rid}')
    for i, rid in enumerate(seed_opd):
        w.finish_opd(rid) if i < 2 else w.state(w.sup / OPD / 'opd-runs' / rid, 'RUNNING', job_id=f'job-{rid}')

    # top-3 x32 evals of the OPD students
    step('opd evals r3', 'prepare_opd_evals', '--group', 'r3', '--launch-batch', '1', *GO)
    step('opd evals seed', 'prepare_opd_evals', '--group', 'r4', '--launch-batch', '2', *GO, '--only', ','.join(seed_opd[:2]))
    step('opd evals r4', 'prepare_opd_evals', '--group', 'r4', '--launch-batch', '3', *GO, '--borrow')
    step('opd evals nothing new', 'prepare_opd_evals', '--group', 'r3', '--launch-batch', '4')

    # pool switches
    states = {rid: read(w.sup / OPD / 'opd-runs' / rid / 'state.json')['status'] for rid in opd_ids(w)}
    queued, running = ([rid for rid, s in states.items() if s == status] for status in ('QUEUED', 'RUNNING'))
    step('switch pool', 'switch_pool', queued[0], running[0], queued[1], *GO)
    w.state(w.sup / OPDEV / 'b3', 'QUEUED', job_id='job-b3')
    step('eval switch', 'eval_switch', *GO, str(w.sup / OPDEV / 'plan-b3.json'), str(w.sup / OPDEV / 'b3'))

    # watchers: one pass each
    step('watch extra', 'watch_extra', *WATCH, stop=w.sup / RULE / 'STOP_WATCH_EXTRA')
    w.state(w.sup / OPDEV / 'b1', 'COMPLETED_MARKERS')
    w.state(w.sup / OPDEV / 'b2', 'COMPLETED_MARKERS')
    for rid in seed_opd[2:] + [r for r in running if PLAN_OF[r.split('-')[3]] == R3][:3]:
        w.finish_opd(rid)
    step('watch opd evals', 'watch_opd_evals', *WATCH, stop=w.sup / OPDEV / 'STOP_WATCHER')
    w.finish(SEEDS, S44, 400)
    step('seed pipeline', 'seed_pipeline', *WATCH, stop=w.sup / SEEDS / 'STOP_PIPELINE')
    step('seed pipeline other pool', 'seed_pipeline', '--no-borrow-pool', *WATCH, stop=w.sup / SEEDS / 'STOP_PIPELINE')
    write(w.sup / RULE / 'plan-rule-seeds-4b-s44.json', {'launched_at': '2026-12-03T00:00:00+00:00'})
    write(w.sup / RULE / 'plan-rule-seeds-1p7b-s44.json', {'n_tasks': 0})
    plan = read(w.sup / OPD / 'opd_plan.json')
    write(w.sup / OPD / 'opd_plan.json', dict(plan, runs=plan['runs'] + [dict(plan['runs'][0], id='q3-opdr-4b-extreme-mb64-s44-t100-to-1p7b')]))
    step('seed pipeline done', 'seed_pipeline', *WATCH, stop=w.sup / SEEDS / 'STOP_PIPELINE')
    return shots


@pytest.fixture(scope='module')
def played(tmp_path_factory):
    """The scenario on the tools in qwen3_v2/: (world, {step: snapshot})."""
    w = World(tmp_path_factory.mktemp('ports'))
    with w.patched():
        return w, play(w)


# ---- what the tools in qwen3_v2/ did in the scenario

LAUNCH_FIELDS = ('status', 'supervisor_pid', 'launched_at', 'authorization')   # what --launch adds to a prepared record


def at(played, step, rel):
    """One plan-directory file as it was after a step (root, timestamps and SDK path normalized)."""
    return played[1][step]['files'][rel]


def dry_files(played, step):
    """The temporary directory the dry run of an eval planner wrote in a scenario step."""
    return dry_dir(played[0].stdout[list(played[1]).index(step)])


def flag(argv, name):
    return argv[argv.index(name) + 1]


def env_of(argv):
    return dict(item.split('=', 1) for item in flag(argv, '--env-vars').split(','))


def test_seed_reruns_copy_their_template_and_change_the_seed(played):
    plan = at(played, 'seeds launch', f'{SEEDS}/plan.json')
    assert [r['id'] for r in plan['runs']] == [S43, S44, S43_17, S44_17] and plan['launched_at'] == '<time>'
    for run in plan['runs']:
        template = at(played, 'seeds launch', f'{R4}/runs/{run["template_run"]}/run.json')
        seed = run['id'][-2:]
        assert run == at(played, 'seeds launch', f'{SEEDS}/runs/{run["id"]}/run.json')
        assert {k for k in run['env'] if run['env'][k] != template['env'].get(k)} == {
            'DATA_SEED', 'RUN_SLOT', 'WANDB_RUN_ID', 'RUN_NAME_SUFFIX', 'EXP_NAME', 'FULL_CHECKPOINT_S3_URI', 'RUN_ARTIFACT_S3_URI'}
        assert run['env']['DATA_SEED'] == seed == str(run['seed']) and f'| seed {seed} |' in run['env']['EXP_NAME']
        assert run['env']['FULL_CHECKPOINT_S3_URI'] == f'{S3}/{SEEDS}/checkpoints/{run["id"]}' == run['checkpoint_s3_uri']
        launch = run['launch_argv']
        assert flag(launch, '--job-name') == flag(template['launch_argv'], '--job-name').replace('q3t4-', 'q3s4-') + f's{seed}'
        assert env_of(launch) == run['env'] and ('--allow-borrowing' in launch) == template['allow_borrowing'] == run['allow_borrowing']
        assert flag(launch, '--code-s3-uri') == template['code_s3_uri'] == run['code_s3_uri']
        sup = run['supervisor_argv']
        run_dir = f'<root>/.scale_train_supervisors/{SEEDS}/runs/{run["id"]}'
        assert sup[sup.index('--') + 1:] == launch and flag(sup, '--name') == run['id']
        assert [flag(sup, f) for f in ('--state-file', '--stop-file', '--pod-log-dir')] == [f'{run_dir}/{n}' for n in ('state.json', 'STOP', 'pod-logs')]
        assert flag(sup, '--completion-s3-uri') == run['checkpoint_s3_uri'] and flag(sup, '--completion-best-hf-s3-uri') == run['artifact_s3_uri']
        assert run['state_path'] == f'.scale_train_supervisors/{SEEDS}/runs/{run["id"]}/state.json' and run['status'] == 'SUPERVISOR_STARTED'
        assert run['authorization'] == AUTHORIZATION   # the --authorization text
    dry = at(played, 'seeds dry', f'{SEEDS}/plan.json')
    assert 'launched_at' not in dry and all(r['status'] == 'PREPARED' for r in dry['runs'])


def test_smallest_rung_changes_the_batch_and_the_step_cap(played):
    plan = at(played, 'smallrung launch', f'{SMALL}/plan.json')
    assert [r['id'] for r in plan['runs']] == [f'q3-{size}-v2tis-{band}-mb{mb}-g16-s42' for size, mb in (('4b', 16), ('1p7b', 32))
                                              for band in ('easy', 'hard', 'very_hard', 'extreme')]
    for run in plan['runs']:
        size, band = run['id'].split('-')[1], run['difficulty']
        template = at(played, 'smallrung launch', f'{PLAN_OF[band]}/runs/{run["template_run"]}/run.json')
        mb, prompts = (16, ('2', '1')) if size == '4b' else (32, ('4', '2'))
        assert run['template_run'] == f'q3-{size}-v2tis-{band}-mb{4 * mb}-g16-s42'
        assert (run['env']['TRAIN_PROMPT_BSZ'], run['env']['TRAIN_PROMPT_MINI_BSZ']) == prompts and run['env']['GEN_PROMPT_BSZ'] == prompts[0]
        assert (run['prompt_batch'], run['total_response_batch'], run['optimizer_response_batch']) == (int(prompts[0]), 2 * mb, mb)
        assert f'minibatch {mb} | rollout {2 * mb}' in run['env']['EXP_NAME'] and 'EARLY_STOPPING_MIGRATE_PATIENCE_FROM' not in run['env']
        assert run['max_steps'] == 2000 and flag(run['supervisor_argv'], '--max-completion-step') == '2000'
        assert flag(run['launch_argv'], '--job-name') == f'q3sr-{size}{LETTER[band]}{mb}'
        assert run['code_s3_uri'] == template['code_s3_uri'] and run['dataset_revision'] == template['dataset_revision']
        assert run['gpus'] == template['gpus'] and run['allow_borrowing'] == template['allow_borrowing']
        assert not any(f'mb{4 * mb}-g16' in a for a in run['supervisor_argv'])


def test_8b_extreme_run(played):
    run = at(played, '8b launch', f'{X8B}/runs/{X8B_RUN}/run.json')
    template = at(played, '8b launch', f'{R4}/runs/q3-4b-v2tis-extreme-mb64-g16-s42/run.json')
    env = run['env']
    assert {k: env[k] for k in ('GEMMA4_MODEL', 'GEMMA4_MODEL_REVISION', 'TRAIN_PROMPT_BSZ', 'TRAIN_PROMPT_MINI_BSZ', 'GEN_PROMPT_BSZ')} == {
        'GEMMA4_MODEL': 'Qwen/Qwen3-8B-Base', 'GEMMA4_MODEL_REVISION': '49e3418fbbbca6ecbdf9608b4d22e5a407081db4',
        'TRAIN_PROMPT_BSZ': '4', 'TRAIN_PROMPT_MINI_BSZ': '2', 'GEN_PROMPT_BSZ': '4'}
    assert env['VERL_FSDP2_WRAP_EMBED_LM_HEAD'] == '0' and env['VLLM_KV_CACHE_MEMORY_BYTES'] == str(16 * 2**30)
    assert env['QWEN_TRAIN_TOKEN_BUDGET'] == env['QWEN_INFER_TOKEN_BUDGET'] == '32768' and 'EARLY_STOPPING_MIGRATE_PATIENCE_FROM' not in env
    assert {k: env[k] for k in ('N_RESP_PER_PROMPT', 'ACTOR_LR', 'TOTAL_TRAINING_STEPS', 'EARLY_STOPPING_PATIENCE', 'DATA_SEED')} == {
        k: template['env'][k] for k in ('N_RESP_PER_PROMPT', 'ACTOR_LR', 'TOTAL_TRAINING_STEPS', 'EARLY_STOPPING_PATIENCE', 'DATA_SEED')}
    launch = run['launch_argv']
    assert flag(launch, '--gpus-per-instance') == '4' and '--allow-borrowing' not in launch and run['allow_borrowing'] is False
    assert flag(launch, '--code-s3-uri') == run['code_s3_uri'] == (
        f'{S3}/code/qwen3-v2-resume-fixed-wandb-sync-4band-8b-wrapembed-0cc63a4465c6320e330d3c0c89c0d28b5e66d93db6cf28bbf96b6ab62a7befd8.tar.gz')
    assert env_of(launch) == env and flag(launch, '--job-name') == 'q3t8-8b-x-m32'
    assert not any('q3-4b' in a for a in run['supervisor_argv']) and flag(run['supervisor_argv'], '--name') == run['id']
    assert run['dataset_revision'] == PIN_R4 and run['status'] == 'SUPERVISOR_STARTED'
    assert run['authorization'] == AUTHORIZATION


def test_supervisors_are_detached_run_in_the_checkout_and_do_not_get_the_callers_aws_profile(played):
    w, shots = played
    started = shots['seed pipeline done']['supervisors']
    assert len(started) == 13 + 4 + 28 + 5 + 11 + 3 + 3   # RL runs, rule eval batches, OPD (sweep, seed, smallest rung), OPD eval batches, switches
    for s in started:
        assert s['cwd'] == '<root>' and s['detached'] and s['stdio'] == [True, True] and s['inherits']
        assert s['aws'] == [None, 'us-west-2', 'us-west-2']
        assert s['argv'][:2] == ['<sdk>', f'<root>/.scale_train_supervisors/{WRAPPER}']   # QWEN3_V2_SUPERVISOR of the scenario
        assert s['log'] == str(Path(flag(s['argv'], '--state-file')).parent / 'supervisor.out')
    assert set(w.profiles) == {'ml-worker'}
    # launcher dry runs and the tools a watcher starts run in the checkout; the manifest check and the cancel take absolute arguments
    assert {(Path(argv[1]).name, str(cwd)) for argv, cwd in w.raw_commands if argv[0] != 'scale-train'} == {
        (name, str(w.root)) for name in ('launch_st_job.py', 'prepare_rule.py', 'prepare_opd_evals.py', 'launch_opd.py')} | {('qwen3_eval_manifest.py', 'None')}


# rule steps by hand from PEAK: START, 2 * START, ... up to the best step, plus the best step (START 100 at rank 0, else 200)
RULE_R4 = {('4b', 'easy'): ([100], [200, 250], [50]), ('4b', 'extreme'): ([100, 200, 400, 800, 1600, 1650], [200, 400, 800, 1050], [200, 400]),
           ('1p7b', 'easy'): ([100, 150], [100], [200]), ('1p7b', 'extreme'): ([100, 200, 400, 800, 900], [200, 400, 500], [200, 300])}


def test_rule_eval_plan_lists_every_rule_checkpoint_and_runs_only_the_new_ones(played):
    plan = at(played, 'rule r4 launch', f'{RULE}/plan-rule-r4.json')
    expected = [(f'q3-{size}-v2tis-{band}-mb{MBS[size][rank]}-g16-s42', step) for size in ('4b', '1p7b') for rank in range(3)
                for band in ('easy', 'extreme') for step in RULE_R4[size, band][rank]]
    assert [(c['run_id'], c['step']) for c in plan['candidates']] == expected and len(expected) == 30
    by_name = {c['name']: c for c in plan['candidates']}
    assert [c['step'] for c in plan['candidates'] if c['optimal']] == [steps[rank][-1] for size in ('4b', '1p7b') for rank in range(3)
                                                                         for band in ('easy', 'extreme') for steps in [RULE_R4[size, band]]]
    c = by_name['q3-4b-v2tis-extreme-mb64-g16-s42-s1600']
    assert (c['flops'], c['band_name'], c['band'], c['size'], c['mb']) == (1600 * 64 * 1e9, 'extreme', 'extreme', '4b', 64)
    # reused: one checkpoint with grades under this eval root, one whose grades are under the old r4 top-5 root
    old = 'q3-4b-v2tis-extreme-mb256-g16-s42-s1050'
    assert by_name[old]['summary_uri'] == f'{S3}/{TOP5["r4"]}/{old}/extreme/summary.json'
    assert all(c['summary_uri'] == f'{S3}/{RULE}/{name}/{c["band"]}/summary.json' for name, c in by_name.items() if name != old)
    tasks = at(played, 'rule r4 launch', f'{RULE}/tasks-rule-r4.json')
    names = [t['name'] for t in tasks['tasks']]
    assert (plan['n_reused'], plan['n_tasks'], len(names)) == (2, 28, 28)
    assert set(by_name) - set(names) == {old, 'q3-4b-v2tis-easy-mb64-g16-s42-s100'}
    assert names[:3] == ['q3-4b-v2tis-easy-mb1024-g16-s42-s50', 'q3-4b-v2tis-extreme-mb64-g16-s42-s100', 'q3-4b-v2tis-easy-mb256-g16-s42-s200']
    sizes = [t['training_id'].split('-')[1] for t in tasks['tasks']]
    assert sizes == sorted(sizes, reverse=True) and all(   # 4B first; within a size by step
        a['step'] <= b['step'] for a, b in zip(tasks['tasks'], tasks['tasks'][1:]) if a['training_id'][:6] == b['training_id'][:6])
    t = tasks['tasks'][1]
    assert t == {'name': names[1], 'band': 'extreme', 'roles': ['rule_checkpoint'], 'step': 100, 'family': 'rl',
                 'source': f's3:{S3}/{R4}/checkpoints/q3-4b-v2tis-extreme-mb64-g16-s42/global_step_100/actor/huggingface',
                 'training_id': 'q3-4b-v2tis-extreme-mb64-g16-s42', 'training_wandb_path': 'rl-distill/DAPO/q3-4b-v2tis-extreme-mb64-g16-s42-20261120',
                 'validation_pct': 100 * by_name[names[1]]['validation']}
    protocol = tasks['protocol']
    assert (protocol['dataset_repo'], protocol['dataset_revision']) == ('JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2', PIN_R4)
    assert sorted(protocol['validation_sha256']) == sorted(PIN_BANDS[PIN_R4])
    assert (protocol['questions'], protocol['samples_per_question'], protocol['temperature']) == (300, 32, 1.0)
    assert tasks['evaluator']['code_s3_uri'] == flag(plan['launch_argv'], '--code-s3-uri') == (
        f'{S3}/code/qwen3-v2-eval32-4band-c84189e500b27ab30f62d44905cec551bb5732df3353703bb2f3bb3901eb42a2.tar.gz')
    # the manifest on disk, its digest in the plan and the job environment, and the S3 object are the same bytes
    raw = (played[0].sup / RULE / 'tasks-rule-r4.json').read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    env = env_of(plan['launch_argv'])
    assert sha == plan['manifest_sha256'] == env['EVAL_TASK_MANIFEST_SHA256']
    assert plan['manifest_s3_uri'] == env['EVAL_TASK_MANIFEST_S3_URI'] == f'{S3}/{RULE}/manifests/tasks-{sha}.json'
    assert {'bucket': 'scale-ml', 'key': f'genai/rl-distill/{RULE}/manifests/tasks-{sha}.json', 'sha256': sha,
            'ContentType': 'application/json'} in played[1]['rule r4 launch']['s3']
    # the dry run before the launch uploaded nothing and wrote nothing into the plan directory: the same plan (without the
    # launch fields), the same manifest and the launcher's dry-run output are in its temporary directory
    assert not played[1]['rule r4 dry']['s3'] and not [f for f in played[1]['rule r4 dry']['files'] if f.startswith(f'{RULE}/')]
    dry = dry_files(played, 'rule r4 dry')
    assert sorted(f.relative_to(dry).as_posix() for f in dry.rglob('*')) == ['plan-rule-r4.json', 'rule-r4', 'rule-r4/dry-run.log', 'tasks-rule-r4.json']
    assert played[0].norm(read(dry / 'plan-rule-r4.json')) == {k: v for k, v in plan.items() if k not in LAUNCH_FIELDS}
    assert (dry / 'tasks-rule-r4.json').read_bytes() == raw and (dry / 'rule-r4/dry-run.log').read_text() == 'dry-run: not launching ScaleTrain job\n'
    assert (env['EVAL_N'], env['EVAL_TP'], env['EVAL_OWN_NLL'], env['EVAL_S3']) == ('32', '1', 'true', f'{S3}/{RULE}')
    # dedicated pool without --borrow; one completion marker per task; the supervisor state lives in <plan dir>/<tag>/
    launch, sup = plan['launch_argv'], plan['supervisor_argv']
    assert '--allow-borrowing' not in launch and flag(launch, '--gpus-per-instance') == '4' and flag(launch, '--job-name') == 'q3ei-rule-r4'
    markers = [sup[i + 1] for i, a in enumerate(sup[:sup.index('--')]) if a == '--completion-marker-s3-uri']
    assert markers == [f'{S3}/{RULE}/{t["name"]}/{t["band"]}/summary.json' for t in tasks['tasks']]
    assert flag(sup, '--state-file') == f'<root>/.scale_train_supervisors/{RULE}/rule-r4/state.json' and sup[sup.index('--') + 1:] == launch
    assert plan['authorization'] == AUTHORIZATION
    # a second dry run of a launched plan changes nothing
    assert played[1]['rule r4 again']['files'] == played[1]['rule r4 launch']['files']
    assert 'already launched; not overwriting' in played[1]['rule r4 again']['stdout'][-1]


def test_rule_evals_of_the_other_groups(played):
    r3 = at(played, 'rule r3 launch', f'{RULE}/plan-rule-r3.json')
    tasks = at(played, 'rule r3 launch', f'{RULE}/tasks-rule-r3.json')
    assert {c['band_name'] for c in r3['candidates']} == {'medium', 'hard'} and {c['band'] for c in r3['candidates']} == {'hard', 'very_hard'}
    assert (tasks['protocol']['dataset_revision'], sorted(tasks['protocol']['validation_sha256'])) == (PIN_R3, sorted(PIN_BANDS[PIN_R3]))
    assert flag(r3['launch_argv'], '--code-s3-uri') == f'{S3}/code/qwen3-v2-eval32-275d89d197ce58483d1892b2a165ebc75acfc0a9d3e721a5ab7dc516ea4914a6.tar.gz'
    assert r3['launch_argv'][-1] == '--allow-borrowing'   # --borrow
    uris = {c['name']: c['summary_uri'] for c in r3['candidates']}
    # @550 has grades under the old r3 top-5 root: reused. @400 is in the old plan without grades: evaluated under the new root.
    assert uris['q3-4b-v2tis-hard-mb64-g16-s42-s550'] == f'{S3}/{TOP5["r3"]}/q3-4b-v2tis-hard-mb64-g16-s42-s550/hard/summary.json'
    assert uris['q3-4b-v2tis-hard-mb64-g16-s42-s400'] == f'{S3}/{RULE}/q3-4b-v2tis-hard-mb64-g16-s42-s400/hard/summary.json'
    assert (r3['n_reused'], r3['n_tasks']) == (1, len(r3['candidates']) - 1)

    seeds = at(played, 'rule seeds', f'{RULE}/plan-rule-seeds-4b-s43.json')   # a seed rerun ranks as the smallest batch: START 100
    assert [(c['run_id'], c['step'], c['optimal']) for c in seeds['candidates']] == [
        (S43, 100, False), (S43, 200, False), (S43, 400, False), (S43, 800, False), (S43, 1150, True)]
    assert at(played, 'rule seeds', f'{RULE}/tasks-rule-seeds-4b-s43.json')['protocol']['dataset_revision'] == PIN_R4
    assert flag(seeds['launch_argv'], '--job-name') == 'q3ei-rule-seeds-4b-s43'

    reused = at(played, 'rule seeds all reused', f'{RULE}/plan-rule-seeds-1p7b-s43.json')   # nothing to run: plan only
    assert (reused['n_tasks'], reused['n_reused']) == (0, 4) and 'launch_argv' not in reused and 'launched_at' not in reused
    assert f'{RULE}/tasks-rule-seeds-1p7b-s43.json' not in played[1]['rule seeds all reused']['files']

    tag = 'rule-extra-q3-4b-v2tis-hard-mb16-g16-s42'   # a run of another plan directory: smallest-batch rank, pin by band
    extra = at(played, 'rule extra', f'{RULE}/plan-{tag}.json')
    assert [(c['step'], c['mb'], c['band_name']) for c in extra['candidates']] == [(100, 16, 'hard'), (200, 16, 'hard'), (350, 16, 'hard')]
    assert at(played, 'rule extra', f'{RULE}/tasks-{tag}.json')['protocol']['dataset_revision'] == PIN_R3
    assert at(played, 'rule extra', f'{RULE}/tasks-{tag}.json')['tasks'][0]['source'] == (
        f's3:{S3}/{SMALL}/checkpoints/q3-4b-v2tis-hard-mb16-g16-s42/global_step_100/actor/huggingface')


RULE_4B = {'hard': ([100, 200, 400, 550], [200, 300], [150]), 'very_hard': ([100, 200, 400, 800], [200, 400, 450], [200]),
           'easy': RULE_R4['4b', 'easy'], 'extreme': RULE_R4['4b', 'extreme']}


def test_opd_runs_one_per_rule_teacher_checkpoint(played):
    runs = at(played, 'opd launch', f'{OPD}/opd_plan.json')['runs']
    existing = {('hard', 64, 550), ('very_hard', 256, 450), ('extreme', 256, 1050)}   # already distilled before the rule
    expected = [(band, mb, step) for band in ('hard', 'very_hard', 'easy', 'extreme') for rank, mb in enumerate(MBS['4b'])
                for step in RULE_4B[band][rank] if (band, mb, step) not in existing]
    assert [r['id'] for r in runs] == [f'q3-opdr-4b-{band}-mb{mb}-t{step}-to-1p7b' for band, mb, step in expected] and len(runs) == 28
    assert [r['allow_borrowing'] for r in runs] == [i % 2 == 1 for i in range(28)]   # pools alternate
    for run, (band, mb, step) in zip(runs, expected):
        teacher, out = f'q3-4b-v2tis-{band}-mb{mb}-g16-s42', f'{S3}/{PLAN_OF[band]}'
        hf = f'{out}/checkpoints/{teacher}/global_step_{step}/actor/huggingface'
        env, launch, sup = run['env'], run['launch_argv'], run['supervisor_argv']
        assert (run['teacher_run'], run['teacher_s3_uri'], env['ONPOLICY_DISTILL_TEACHER_S3_URI']) == (teacher, hf, hf)
        assert (run['teacher_checkpoint'], run['teacher_best_step'], run['teacher_rule_optimal']) == (step, step, step == RULE_4B[band][MBS['4b'].index(mb)][-1])
        assert run['code_s3_uri'] == flag(launch, '--code-s3-uri') == (ICEPOP_R3 if PLAN_OF[band] == R3 else ICEPOP_R4)
        assert (env['RUN_SLOT'], env['WANDB_RUN_ID']) == (run['id'], f'{run["id"]}-20261202')
        assert env['FULL_CHECKPOINT_S3_URI'] == f'{out}/opd-checkpoints/{run["id"]}' == flag(sup, '--completion-s3-uri')
        assert env['RUN_ARTIFACT_S3_URI'] == f'{out}/opd-artifacts/{run["id"]}' == flag(sup, '--completion-best-hf-s3-uri')
        assert env['EXP_NAME'] == f'OPD IcePop bs32 | 4B RL TIS {"r3" if PLAN_OF[band] == R3 else "r4"} v2 {band} mb{mb} to Qwen3-1.7B base @{step} | val x16 | seed 42'
        assert (env['TRAIN_PROMPT_BSZ'], env['N_RESP_PER_PROMPT'], env['TOTAL_TRAINING_STEPS'], env['VALIDATION_REPEATS']) == ('32', '1', '250', '16')
        assert (env['ACTOR_LR'], env['ROLLOUT_IS_THRESHOLD'], env['ONPOLICY_DISTILL_LOSS_MODE'], env['EARLY_STOPPING_PATIENCE']) == ('2e-6', '0.5_2.0', 'k1', '1000')
        assert env_of(launch) == env and flag(launch, '--job-name') == f'q3or-{LETTER[band]}{mb}t{step}' and flag(launch, '--gpus-per-instance') == '2'
        assert ('--allow-borrowing' in launch) == run['allow_borrowing'] and sup[sup.index('--') + 1:] == launch
        run_dir = f'<root>/.scale_train_supervisors/{OPD}/opd-runs/{run["id"]}'
        assert (run['run_dir'], flag(sup, '--name'), flag(sup, '--state-file')) == (run_dir, run['id'], f'{run_dir}/state.json')
        assert flag(sup, '--max-completion-step') == '250' and flag(sup, '--expected-completion-world-size') == '2'
    assert {r['authorization'] for r in runs} == {AUTHORIZATION}
    files = played[1]['opd launch']['files']
    assert len({f.split('/')[2] for f in files if f.startswith(f'{OPD}/opd-runs/')}) == 28   # no other run directory is made
    # a dry run writes the run records and launches nothing
    assert f'{OPD}/opd_plan.json' not in played[1]['opd dry']['files'] and len(played[1]['opd dry']['supervisors']) == len(played[1]['rule extra']['supervisors'])
    assert at(played, 'opd dry', f'{OPD}/opd-runs/{runs[0]["id"]}/run.json') == {k: v for k, v in runs[0].items() if k not in LAUNCH_FIELDS}
    # a second launch finds every run in the plan
    assert played[1]['opd again']['files'] == played[1]['opd smallrung']['files']
    assert played[1]['opd again']['stdout'][-1].count('SKIP exists') == 28


def test_opd_runs_from_a_seed_rerun_and_from_the_smallest_rung(played):
    after_seed = at(played, 'opd seed', f'{OPD}/opd_plan.json')['runs'][28:]
    assert [r['id'] for r in after_seed] == [f'q3-opdr-4b-extreme-mb64-s43-t{s}-to-1p7b' for s in (100, 200, 400, 800, 1150)]
    assert all(r['allow_borrowing'] and r['teacher_run'] == S43 and r['code_s3_uri'] == ICEPOP_R4 for r in after_seed)   # --borrow
    assert after_seed[0]['teacher_s3_uri'] == f'{S3}/{SEEDS}/checkpoints/{S43}/global_step_100/actor/huggingface'
    assert flag(after_seed[0]['launch_argv'], '--job-name') == 'q3or-x64s43t100'
    small = at(played, 'opd smallrung', f'{OPD}/opd_plan.json')['runs'][33:]
    assert [r['id'] for r in small] == [f'q3-opdr-4b-{band}-mb16-t{s}-to-1p7b' for band, steps in (
        ('hard', (100, 200, 350)), ('very_hard', (100, 200)), ('easy', (100,)), ('extreme', (100, 200, 400, 800, 900))) for s in steps]
    assert not any(r['allow_borrowing'] for r in small)   # no --borrow: dedicated pool
    assert [r['code_s3_uri'] for r in small] == [ICEPOP_R3] * 5 + [ICEPOP_R4] * 6


def top3(rid):
    val = dict(opd_curve(rid))
    return sorted((s for s in val if s > 0), key=lambda s: (-val[s], s))[:3]


def test_opd_student_evals_take_the_three_best_validation_checkpoints(played):
    w, shots = played
    done = {rid for rid in opd_ids(w) if (w.sup / OPD / 'curves.json').exists() and rid in read(w.sup / OPD / 'curves.json')}
    b1 = at(played, 'opd evals r3', f'{OPDEV}/plan-b1.json')
    new, reused = [r for r in b1['runs'] if 'reused_from' not in r], [r for r in b1['runs'] if 'reused_from' in r]
    assert (b1['group'], b1['k'], b1['batch'], b1['n_tasks']) == ('r3', 3, 1, 3 * len(new)) and len(new) == 6
    assert all(r['band'] in ('hard', 'very_hard') and r['run_id'] in done for r in new)
    for r in new:
        assert [c['step'] for c in r['candidates']] == top3(r['run_id']) and r['best_step'] == top3(r['run_id'])[0]
        assert [c['summary_uri'] for c in r['candidates']] == [f'{S3}/{OPDEV}/{r["run_id"]}-s{s}/{r["band"]}/summary.json' for s in top3(r['run_id'])]
    ties = dict(opd_curve(new[0]['run_id']))   # the synthetic curves tie: the earlier step wins
    assert len({ties[s] for s in top3(new[0]['run_id'])}) < 3
    # the runs distilled before the rule: top 3 of their 5 old x32 evals (ties -> earlier step), no new tasks
    assert [(r['run_id'], [c['step'] for c in r['candidates']], r['reused_from']) for r in reused] == [
        ('q3-opdt3-4b-hard-mb64-to-1p7b-s42', [105, 150, 200], f'<root>/.scale_train_supervisors/{TOP5["r3"]}/plan-b1.json'),
        ('q3-opdt3-4b-very_hard-mb256-to-1p7b-s42', [50, 60, 70], f'<root>/.scale_train_supervisors/{TOP5["r3"]}/plan-b1.json')]
    tasks = at(played, 'opd evals r3', f'{OPDEV}/tasks-b1.json')
    assert [t['name'] for t in tasks['tasks']] == [c['name'] for r in new for c in r['candidates']]
    assert (tasks['protocol']['dataset_revision'], tasks['tasks'][0]['roles'], tasks['tasks'][0]['family']) == (PIN_R3, ['near_best_checkpoint'], 'opd')
    assert tasks['tasks'][0]['source'] == f's3:{S3}/{R3}/opd-checkpoints/{new[0]["run_id"]}/global_step_{top3(new[0]["run_id"])[0]}/actor/huggingface'
    assert '--allow-borrowing' not in b1['launch_argv'] and flag(b1['launch_argv'], '--job-name') == 'q3ei-opdr-b1'
    assert b1['authorization'] == AUTHORIZATION
    assert flag(b1['supervisor_argv'], '--state-file') == f'<root>/.scale_train_supervisors/{OPDEV}/b1/state.json'

    b2 = at(played, 'opd evals seed', f'{OPDEV}/plan-b2.json')   # --only: these runs, no reuse entries, dedicated pool
    assert [r['run_id'] for r in b2['runs']] == opd_ids(w, '-s43-t')[:2] and '--allow-borrowing' not in b2['launch_argv']
    b3 = at(played, 'opd evals r4', f'{OPDEV}/plan-b3.json')
    assert {r['band'] for r in b3['runs']} == {'easy', 'extreme'} and not {r['run_id'] for r in b3['runs']} & {r['run_id'] for r in b2['runs']}
    assert [(c['step'], c['validation']) for c in b3['runs'][-1]['candidates']] == [(25, 0.5), (10, 0.4), (15, 0.3)]
    assert b3['runs'][-1]['run_id'] == 'q3-opdt3-4b-extreme-mb256-to-1p7b-s42-s42t1050' and b3['launch_argv'][-1] == '--allow-borrowing'
    assert at(played, 'opd evals r4', f'{OPDEV}/tasks-b3.json')['protocol']['dataset_revision'] == PIN_R4
    # no finished run without a batch: nothing is written
    assert shots['opd evals nothing new']['files'] == shots['opd evals r4']['files']


def test_pool_switches_move_only_queued_jobs(played):
    w, shots = played
    before, after = shots['opd evals nothing new'], shots['switch pool']
    lines = after['stdout'][-1].splitlines()   # switch_pool QUEUED RUNNING QUEUED
    moved, kept, back = lines[0].split()[1], lines[1].split()[3], lines[2].split()[1]
    assert [line.split()[0] for line in lines] == ['SWITCHED', 'SKIP', 'SWITCHED'] and lines[1] == f'SKIP not queued {kept} RUNNING'
    for rid, was in ((moved, False), (back, True)):
        old, new = before['files'][f'{OPD}/opd-runs/{rid}/run.json'], after['files'][f'{OPD}/opd-runs/{rid}/run.json']
        assert old['allow_borrowing'] is was and new['allow_borrowing'] is not was
        assert new['launch_argv'] == [a for a in old['launch_argv'] if a != '--allow-borrowing'] + ['--allow-borrowing'] * (not was)
        i = old['supervisor_argv'].index('--')
        assert new['supervisor_argv'] == old['supervisor_argv'][:i + 1] + new['launch_argv']
        assert new['pool_history'] == [{'at': '<time>', 'from_borrowing': was, 'cancelled_job': f'job-{rid}', 'authorization': AUTHORIZATION}]
        assert {k: v for k, v in new.items() if k not in ('launch_argv', 'supervisor_argv', 'allow_borrowing', 'supervisor_pid', 'pool_history')} == {
            k: v for k, v in old.items() if k not in ('launch_argv', 'supervisor_argv', 'allow_borrowing', 'supervisor_pid')}
        archive = f'{OPD}/opd-runs/{rid}/prev-{"borrow" if was else "noborrow"}-<time>'   # the old supervisor's files move aside
        assert after['files'][f'{archive}/state.json'] == before['files'][f'{OPD}/opd-runs/{rid}/state.json']
        assert f'{archive}/STOP' in after['files'] and f'{OPD}/opd-runs/{rid}/state.json' not in after['files']
    # per moved run: the new launch is dry-run, then the queued job is cancelled; nothing is run for the RUNNING one
    assert after['commands'][len(before['commands']):] == [
        command for rid in (moved, back)
        for command in ({'argv': after['files'][f'{OPD}/opd-runs/{rid}/run.json']['launch_argv'] + ['--dry-run'], 'cwd': '<root>'},
                        {'argv': ['scale-train', 'cancel', 'job', f'job-{rid}'], 'cwd': None})]
    assert after['files'][f'{OPD}/opd-runs/{kept}/run.json'] == before['files'][f'{OPD}/opd-runs/{kept}/run.json']
    assert len(after['supervisors']) == len(before['supervisors']) + 2

    plan, switched = after['files'][f'{OPDEV}/plan-b3.json'], shots['eval switch']['files'][f'{OPDEV}/plan-b3.json']
    assert plan['launch_argv'][-1] == '--allow-borrowing' and switched['launch_argv'] == plan['launch_argv'][:-1]
    assert switched['supervisor_argv'] == plan['supervisor_argv'][:plan['supervisor_argv'].index('--') + 1] + switched['launch_argv']
    assert switched['pool_history'] == [{'at': '<time>', 'from_borrowing': True, 'cancelled_job': 'job-b3', 'authorization': AUTHORIZATION}]
    files = shots['eval switch']['files']   # the batch directory moves aside whole; the new one holds only the new supervisor's log
    assert files[f'{OPDEV}/b3-prev-borrow-<time>/state.json'] == {'status': 'QUEUED', 'job_id': 'job-b3'}
    assert sorted(f for f in files if f.startswith(f'{OPDEV}/b3/')) == [f'{OPDEV}/b3/supervisor.out']
    assert shots['eval switch']['commands'][-2:] == [{'argv': switched['launch_argv'] + ['--dry-run'], 'cwd': '<root>'},
                                                    {'argv': ['scale-train', 'cancel', 'job', 'job-b3'], 'cwd': None}]


def test_watchers_start_the_next_stage_for_finished_runs(played):
    w, shots = played
    python, sup = str(w.root / '.venv/bin/python'), str(w.sup)
    raw = [argv for argv, cwd in w.raw_commands if Path(argv[1]).name in STAGES]
    counts = [len(shots[s]['commands']) for s in ('eval switch', 'watch extra', 'watch opd evals', 'seed pipeline', 'seed pipeline other pool')]
    assert len(raw) == counts[-1] - counts[0] and all(argv[0] == python for argv in raw)
    assert all(argv[-2:] == ['--authorization', WATCHER_AUTHORIZATION] for argv in raw)   # the watcher's text goes to the planner
    extra, opd_evals, pipeline, other_pool = ([argv[:-2] for argv in raw[a - counts[0]:b - counts[0]]] for a, b in zip(counts, counts[1:]))
    # watch_extra: every finished run of the smallest rung without a launched plan; the 8B run and three 1.7B runs still train
    assert extra == [[python, str(V2 / 'prepare_rule.py'), '--group', 'extra', '--run-dir', f'{sup}/{SMALL}', '--only', rid,
                      '--tag', f'rule-extra-{rid}', '--launch', '--borrow']
                     for rid in ('q3-1p7b-v2tis-hard-mb32-g16-s42', 'q3-4b-v2tis-easy-mb16-g16-s42', 'q3-4b-v2tis-extreme-mb16-g16-s42',
                                 'q3-4b-v2tis-very_hard-mb16-g16-s42')]
    assert at(played, 'watch extra', f'{RULE}/watch_extra_heartbeat.json') == {'at': '<time>', 'todo': 8}
    # watch_opd_evals: finished seed-teacher students first, in one batch on the dedicated pool; then r3 with 3 finished runs
    seed_opd = opd_ids(w, '-s43-t')
    assert opd_evals == [[python, str(V2 / 'prepare_opd_evals.py'), '--group', 'r4', '--launch-batch', '4', '--launch', '--only', ','.join(seed_opd[2:])],
                         [python, str(V2 / 'prepare_opd_evals.py'), '--group', 'r3', '--launch-batch', '5', '--launch', '--borrow']]
    assert at(played, 'watch opd evals', f'{OPDEV}/watcher_heartbeat.json') == {
        'at': '<time>', 'running_batches': [3], 'pending': {'r3': 3}, 'unfinished': {'r3': 9, 'r4': 14}}
    # seed_pipeline: rule evals and (4B only) rule-teacher OPD for the rerun that finished; --no-borrow-pool drops --borrow
    assert pipeline == [[python, str(V2 / 'prepare_rule.py'), '--group', 'seeds', '--only', S44, '--tag', 'rule-seeds-4b-s44', '--launch', '--borrow'],
                        [python, str(V2 / 'launch_opd.py'), '--seed', S44, '--launch', '--borrow']]
    assert other_pool == [argv[:-1] for argv in pipeline]
    assert at(played, 'seed pipeline', f'{SEEDS}/pipeline_heartbeat.json') == {'at': '<time>', 'todo': 2}
    assert f'{SEEDS}/PIPELINE_DONE' not in shots['seed pipeline other pool']['files']
    done = shots['seed pipeline done']
    assert done['files'][f'{SEEDS}/PIPELINE_DONE'] == '<time>\n' and done['files'][f'{SEEDS}/pipeline_heartbeat.json'] == {'at': '<time>', 'todo': 0}
    assert len(done['commands']) == counts[-1] and 'all seed reruns handled; exiting' in done['stdout'][-1]
    assert not [out for out in done['stdout'] if 'TICK_ERROR' in out]


def test_planners_read_the_curves_of_their_own_plan_directories_once(played):
    loads = {step: shot['board_loads'] for step, shot in played[1].items()}
    assert loads['rule r4 launch'] == loads['rule r3 launch'] == loads['opd launch'] == [[R3, R4]]
    assert loads['rule seeds'] == loads['opd seed'] == [[SEEDS]]
    assert loads['rule extra'] == loads['opd smallrung'] == [[SMALL]]


def test_planners_and_switches_write_private_files(played):
    """Launch records can hold the job environment, so every tool that writes them sets umask 077 (World.step starts it
    under 022). dry-run.log and supervisor.out are files only the tools create."""
    sup = played[0].sup
    made = [p for p in sup.rglob('*') if p.name in ('dry-run.log', 'supervisor.out')]
    assert {p.relative_to(sup).parts[0] for p in made} == {SEEDS, SMALL, X8B, RULE, OPD, OPDEV}
    assert (sup / OPDEV / 'b3/supervisor.out') in made   # started by eval_switch.py
    assert not [p for p in made if p.stat().st_mode & 0o077]


# ---- single cases on a fresh tree

@pytest.fixture
def world(tmp_path):
    w = World(tmp_path)
    with w.patched():
        yield w


def tree(w):
    """{file under the plan root: its bytes}."""
    return {p.relative_to(w.sup).as_posix(): p.read_bytes() for p in sorted(w.sup.rglob('*')) if p.is_file()}


def test_rl_plan_refuses_a_checkpoint_prefix_that_has_objects(world):
    world.s3.keys.add(f'genai/rl-distill/{SEEDS}/checkpoints/{S44}/global_step_10/actor/model.pt')
    with pytest.raises(AssertionError, match=S44):
        world.step('prepare_rl_extreme_seeds', *LAUNCH)
    assert not world.supervisors and not (world.sup / SEEDS / 'plan.json').exists()


def test_rule_evals_need_a_finished_run_and_an_existing_checkpoint(world):
    world.step('prepare_rl_extreme_seeds')
    world.state(world.sup / SEEDS / 'runs' / S43, 'RUNNING')
    with pytest.raises(AssertionError, match='RUNNING'):
        world.step('prepare_rule', '--group', 'seeds', '--only', S43, '--tag', 't', *LAUNCH)
    world.finish(SEEDS, S43, 300)
    world.s3.head_object = lambda Bucket, Key: (_ for _ in ()).throw(FakeS3.exceptions.ClientError(Key))   # no export on S3
    with pytest.raises(AssertionError, match='global_step_100/actor/huggingface'):
        world.step('prepare_rule', '--group', 'seeds', '--only', S43, '--tag', 't', *LAUNCH)
    assert not world.supervisors and not world.s3.puts


@pytest.mark.parametrize('tool', PLANNERS + WATCHERS + SWITCHES)
def test_launch_needs_an_authorization_text(world, tool):
    target = queued(world, tool)[0] if tool in SWITCHES else ()   # a switch is given a queued run / batch it could move
    before = tree(world)
    for argv in (('--launch',), ('--launch', '--authorization'), ('--launch', '--authorization', ' '), ('--launch', '--authorization', '--borrow')):
        with pytest.raises(SystemExit, match='--launch needs --authorization TEXT'):
            world.step(tool, *target, *argv)
    assert tree(world) == before and not world.raw_commands and not world.supervisors and not world.s3.puts


@pytest.mark.parametrize('tool', PLANNERS + WATCHERS + SWITCHES + ('plot_seeds',))
def test_help_prints_the_usage_and_does_nothing(world, tool, monkeypatch):
    monkeypatch.chdir(world.root)
    before = sorted(str(p) for p in world.root.rglob('*'))
    for option in ('--help', '-h'):
        with pytest.raises(SystemExit) as stop:
            world.step(tool, option)
        assert stop.value.code == 0 and f'Usage: {tool}.py' in world.stdout[-1]
    assert sorted(str(p) for p in world.root.rglob('*')) == before   # no plan file, no temporary directory, no --help.png
    assert not world.raw_commands and not world.supervisors and not world.profiles


RL_PLANNERS = {'prepare_rl_extreme_seeds': (SEEDS, 4), 'prepare_rl_smallrung': (SMALL, 8), 'prepare_rl_8b_extreme': (X8B, 1)}


@pytest.mark.parametrize('tool', sorted(RL_PLANNERS))
def test_rl_planners_leave_launched_runs_as_they_are(world, tool):
    plan, n = RL_PLANNERS[tool]
    world.step(tool, *LAUNCH)
    assert len(world.supervisors) == n
    assert all(read(record)['authorization'] == 'single case' for record in (world.sup / plan / 'runs').glob('*/run.json'))
    before, commands = tree(world), len(world.commands)
    for argv in ((), ('--launch', '--authorization', 'again')):   # a dry check and a second launch
        assert world.step(tool, *argv).count('already launched; not overwriting') == n
    assert tree(world) == before and len(world.supervisors) == n and len(world.commands) == commands


def test_rl_planner_launches_only_the_runs_no_supervisor_has_started(world):
    """A run directory with a state.json belongs to a launched run, whatever its run.json says."""
    world.step('prepare_rl_extreme_seeds')   # four prepared runs
    records = {rid: world.sup / SEEDS / 'runs' / rid / 'run.json' for rid in (S43, S43_17)}
    for rid in records:
        world.state(world.sup / SEEDS / 'runs' / rid, 'QUEUED', job_id=f'job-{rid}')
    kept = {rid: record.read_bytes() for rid, record in records.items()}
    out = world.step('prepare_rl_extreme_seeds', *LAUNCH)
    assert [flag(s['argv'], '--name') for s in world.supervisors] == [S44, S44_17] and out.splitlines()[-1] == 'launched 2'
    assert {rid: record.read_bytes() for rid, record in records.items()} == kept
    statuses = {r['id']: r['status'] for r in read(world.sup / SEEDS / 'plan.json')['runs']}
    assert statuses == {S43: 'PREPARED', S44: 'SUPERVISOR_STARTED', S43_17: 'PREPARED', S44_17: 'SUPERVISOR_STARTED'}


@pytest.mark.parametrize('on_record', ['launched_at in the plan file', 'state.json of the supervisor'])
def test_eval_planners_leave_a_launched_plan_as_it_is(world, on_record):
    world.step('prepare_rule', '--group', 'r4', *LAUNCH)
    world.step('launch_opd', *LAUNCH)
    first, second = opd_ids(world)[:2]   # two students of group r3
    world.finish_opd(first)
    world.step('prepare_opd_evals', '--group', 'r3', '--launch-batch', '1', *LAUNCH)   # the student and the two reused teachers
    plans = {world.sup / RULE / 'plan-rule-r4.json': world.sup / RULE / 'rule-r4', world.sup / OPDEV / 'plan-b1.json': world.sup / OPDEV / 'b1'}
    assert {read(plan)['authorization'] for plan in plans} == {'single case'}
    if on_record.startswith('state.json'):   # a plan file that lost its launch time, next to a running supervisor
        for plan, state_dir in plans.items():
            write(plan, {k: v for k, v in read(plan).items() if k != 'launched_at'})
            world.state(state_dir, 'IN_PROGRESS')
    world.finish_opd(second)   # a student without a batch: planning batch 1 again would replace the launched plan with it
    before, started, puts = tree(world), len(world.supervisors), len(world.s3.puts)
    for launch in ((), ('--launch', '--authorization', 'again')):
        assert 'plan rule-r4 already launched; not overwriting' in world.step('prepare_rule', '--group', 'r4', *launch)
        assert world.step('prepare_opd_evals', '--group', 'r3', '--launch-batch', '1', *launch) == 'batch 1 already launched; not overwriting\n'
    assert tree(world) == before and (len(world.supervisors), len(world.s3.puts)) == (started, puts)
    dry = dry_dir(world.step('prepare_opd_evals', '--group', 'r3', '--launch-batch', '2'))   # the next batch takes it, and nothing of batch 1
    assert [r['run_id'] for r in read(dry / 'plan-b2.json')['runs']] == [second]


def test_eval_planners_without_launch_write_nothing_into_the_plan_directories(world):
    world.step('launch_opd', *LAUNCH)
    world.finish_opd(opd_ids(world)[0])
    before, started, puts = tree(world), len(world.supervisors), len(world.s3.puts)
    for plan_dir, tag, argv in ((RULE, 'rule-r4', ('prepare_rule', '--group', 'r4')),
                                (OPDEV, 'b7', ('prepare_opd_evals', '--group', 'r3', '--launch-batch', '7'))):
        dry = dry_dir(world.step(*argv))   # the plan a launch would write is in a new temporary directory
        assert dry.parent == world.root / 'tmp'
        assert sorted(f.relative_to(dry).as_posix() for f in dry.rglob('*')) == sorted([f'plan-{tag}.json', f'tasks-{tag}.json', tag, f'{tag}/dry-run.log'])
        plan = read(dry / f'plan-{tag}.json')
        assert plan['n_tasks'] == len(read(dry / f'tasks-{tag}.json')['tasks']) > 0 and not set(plan) & set(LAUNCH_FIELDS)
        assert flag(plan['supervisor_argv'], '--state-file') == str(world.sup / plan_dir / tag / 'state.json')
    assert tree(world) == before and (len(world.supervisors), len(world.s3.puts)) == (started, puts)


THEIR_LAUNCH = {'launched_at': '2026-12-05T00:00:00+00:00', 'supervisor_pid': 77, 'runs': []}   # batch 1 as another process launched it


def test_dry_opd_eval_plan_keeps_a_launch_record_written_while_it_ran(world, monkeypatch):
    """A running watcher can launch batch N at any moment of a dry run for the same N, here as late as the launcher's dry-run."""
    world.step('launch_opd', *LAUNCH)
    world.finish_opd(opd_ids(world)[0])
    record, run = world.sup / OPDEV / 'plan-b1.json', world.run

    def run_then_launch(argv, **kwargs):
        if argv[-1] == '--dry-run':
            write(record, THEIR_LAUNCH)
        return run(argv, **kwargs)
    monkeypatch.setattr(subprocess, 'run', run_then_launch)
    world.step('prepare_opd_evals', '--group', 'r3', '--launch-batch', '1')
    assert read(record) == THEIR_LAUNCH and [p.name for p in (world.sup / OPDEV).iterdir()] == ['plan-b1.json']


def test_opd_eval_launch_stops_when_the_batch_was_launched_while_it_was_prepared(world, monkeypatch):
    world.step('launch_opd', *LAUNCH)
    world.finish_opd(opd_ids(world)[0])
    record, head, started, puts = world.sup / OPDEV / 'plan-b1.json', world.s3.head_object, len(world.supervisors), len(world.s3.puts)

    def head_then_launch(**kwargs):   # the other launch lands while this one checks its checkpoints on S3
        write(record, THEIR_LAUNCH)
        return head(**kwargs)
    monkeypatch.setattr(world.s3, 'head_object', head_then_launch)
    with pytest.raises(AssertionError, match='batch 1 was launched while this plan was being prepared'):
        world.step('prepare_opd_evals', '--group', 'r3', '--launch-batch', '1', *LAUNCH)
    assert read(record) == THEIR_LAUNCH and [p.name for p in (world.sup / OPDEV).iterdir()] == ['plan-b1.json']
    assert (len(world.supervisors), len(world.s3.puts)) == (started, puts)


@pytest.mark.parametrize('tool', ['prepare_opd_evals', 'prepare_rule'])
def test_eval_launch_keeps_a_launch_record_written_during_its_launcher_dry_run(world, tool, monkeypatch):
    """The last moment before the planner writes its plan file: the other launch must be found there, not after the write."""
    world.step('launch_opd', *LAUNCH)
    world.finish_opd(opd_ids(world)[0])
    record, argv, message = {
        'prepare_opd_evals': (world.sup / OPDEV / 'plan-b1.json', ('--group', 'r3', '--launch-batch', '1'), 'batch 1 was launched while this plan was being prepared'),
        'prepare_rule': (world.sup / RULE / 'plan-rule-r4.json', ('--group', 'r4'), 'plan rule-r4 was launched while it was being prepared')}[tool]
    run, started, puts = world.run, len(world.supervisors), len(world.s3.puts)

    def run_then_launch(argv, **kwargs):
        if argv[-1] == '--dry-run':
            write(record, THEIR_LAUNCH)
        return run(argv, **kwargs)
    monkeypatch.setattr(subprocess, 'run', run_then_launch)
    with pytest.raises(AssertionError, match=message):
        world.step(tool, *argv, *LAUNCH)
    assert read(record) == THEIR_LAUNCH and (len(world.supervisors), len(world.s3.puts)) == (started, puts)


def test_rule_seeds_group_needs_only_and_tag(world):
    """The seed reruns are evaluated one plan per rerun; a group-wide plan would not know those plans' checkpoints."""
    before = tree(world)
    for argv in ((), ('--only', S43), ('--tag', 'rule-seeds-4b-s43')):
        with pytest.raises(SystemExit, match='--group seeds needs --only RUN_IDS --tag TAG'):
            world.step('prepare_rule', '--group', 'seeds', *argv, *LAUNCH)
    assert tree(world) == before and not world.profiles and not world.raw_commands


def test_launch_opd_leaves_the_run_directory_of_an_earlier_opd_run_alone(world):
    """q3-opdt3-<teacher>-to-1p7b-s42 is the id of the OPD run from a teacher's best checkpoint, launched before the rule."""
    earlier = world.sup / OPD / 'opd-runs/q3-opdt3-4b-hard-mb64-to-1p7b-s42'
    world.state(earlier, 'IN_PROGRESS', job_id='job-earlier')
    (earlier / 'monitor.log').write_text('polling\n')
    before = {p.name: p.read_bytes() for p in earlier.iterdir()}
    world.step('launch_opd')
    assert {p.name: p.read_bytes() for p in earlier.iterdir()} == before


def test_watchers_without_launch_print_the_planner_commands_and_write_nothing(world):
    small, student = 'q3-4b-v2tis-hard-mb16-g16-s42', 'q3-opdr-4b-extreme-mb64-s43-t100-to-1p7b'
    world.state(world.sup / SMALL / 'runs' / small, 'COMPLETED_RECEIPTS')
    world.state(world.sup / X8B / 'runs' / X8B_RUN, 'RUNNING')
    world.state(world.sup / SEEDS / 'runs' / S44, 'COMPLETED_RECEIPTS')
    world.state(world.sup / OPD / 'opd-runs' / student, 'COMPLETED_RECEIPTS')
    write(world.sup / OPD / 'opd_plan.json', {'runs': [{'id': student, 'difficulty': 'extreme', 'run_dir': str(world.sup / OPD / 'opd-runs' / student)}]})
    for prepared in (world.sup / SMALL / 'runs/q3-1p7b-v2tis-easy-mb32-g16-s42', world.sup / SEEDS / 'runs' / S43):
        write(prepared / 'run.json', {})   # planned but not launched: no state.json yet
    before = tree(world)
    printed = [line.split(' WOULD RUN ')[1] for tool in WATCHERS for line in world.step(tool).splitlines()]
    assert printed == [' '.join([str(world.root / '.venv/bin/python'), str(V2 / script), *argv]) for script, *argv in (
        ('prepare_rule.py', '--group', 'extra', '--run-dir', str(world.sup / SMALL), '--only', small, '--tag', f'rule-extra-{small}', '--launch', '--borrow'),
        ('prepare_opd_evals.py', '--group', 'r4', '--launch-batch', '1', '--launch', '--only', student),
        ('prepare_rule.py', '--group', 'seeds', '--only', S44, '--tag', 'rule-seeds-4b-s44', '--launch', '--borrow'),
        ('launch_opd.py', '--seed', S44, '--launch', '--borrow'))]
    # no planner is started; no heartbeat and no PIPELINE_DONE is written
    assert tree(world) == before and not world.raw_commands and not world.supervisors and not world.s3.puts


def test_watchers_count_a_supervised_plan_without_a_launch_time_as_launched(world):
    """A plan file without launched_at next to a state.json of its supervisor: no watcher plans its runs again."""
    small, student = 'q3-4b-v2tis-hard-mb16-g16-s42', 'q3-opdr-4b-extreme-mb64-s44-t100-to-1p7b'
    world.state(world.sup / SMALL / 'runs' / small, 'COMPLETED_RECEIPTS')
    world.state(world.sup / SEEDS / 'runs' / S44, 'COMPLETED_RECEIPTS')
    world.state(world.sup / OPD / 'opd-runs' / student, 'COMPLETED_RECEIPTS')
    write(world.sup / OPD / 'opd_plan.json', {'runs': [{'id': student, 'difficulty': 'extreme', 'run_dir': str(world.sup / OPD / 'opd-runs' / student)}]})
    for plan_dir, tag, plan in ((RULE, f'rule-extra-{small}', {'n_tasks': 2}), (RULE, 'rule-seeds-4b-s44', {'n_tasks': 2}),
                                (OPDEV, 'b1', {'n_tasks': 3, 'runs': [{'run_id': student}]})):
        write(world.sup / plan_dir / f'plan-{tag}.json', plan)
        world.state(world.sup / plan_dir / tag, 'IN_PROGRESS')
    assert [world.step(tool) for tool in WATCHERS] == ['', '', '']


def queued(world, tool):
    """A queued OPD run (dedicated pool) and a queued eval batch (borrowing pool) -> (argv of the switch, launch argv after it,
    file with the launch record, directory the supervisor writes to)."""
    launch = ['/usr/bin/python3', 'launch_st_job.py']
    run_dir, plan, batch = world.sup / OPD / 'opd-runs/q3-opdr-x', world.sup / OPDEV / 'plan-b1.json', world.sup / OPDEV / 'b1'
    write(run_dir / 'run.json', {'id': 'q3-opdr-x', 'allow_borrowing': False, 'supervisor_pid': 1, 'launch_argv': launch,
                                 'supervisor_argv': ['sup', '--'] + launch})
    world.state(run_dir, 'QUEUED', job_id='job-x')
    write(plan, {'supervisor_pid': 1, 'launch_argv': launch + ['--allow-borrowing'], 'supervisor_argv': ['sup', '--'] + launch + ['--allow-borrowing']})
    world.state(batch, 'QUEUED', job_id='job-1')
    if tool == 'switch_pool':
        return ('q3-opdr-x',), launch + ['--allow-borrowing'], run_dir / 'run.json', run_dir
    return (str(plan), str(batch)), launch, plan, batch


@pytest.mark.parametrize('tool', SWITCHES)
def test_switch_without_launch_dry_runs_the_new_launch_and_reports(world, tool):
    argv, launch, record, state_dir = queued(world, tool)
    before = tree(world)
    assert world.step(tool, *argv) == {'switch_pool': 'DRY q3-opdr-x would cancel job-x and restart with borrowing -> True\n',
                                       'eval_switch': 'DRY b1 would cancel job-1 and restart with borrowing -> False\n'}[tool]
    assert [c['argv'] for c in world.commands] == [launch + ['--dry-run']]
    assert tree(world) == before and not world.supervisors


@pytest.mark.parametrize('tool', SWITCHES)
def test_switch_cancels_nothing_when_the_new_launch_fails_its_dry_run(world, tool):
    argv, launch, record, state_dir = queued(world, tool)
    before, ran = tree(world), []

    def run(command, **kwargs):
        ran.append(command)
        return subprocess.CompletedProcess(command, 2, '', 'launch_st_job.py: error: unrecognized arguments\n')
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(subprocess, 'run', run)
        with pytest.raises(AssertionError):
            world.step(tool, *argv, *LAUNCH)
    assert ran == [launch + ['--dry-run']]   # no cancel command
    assert tree(world) == before and not world.supervisors   # no STOP file, nothing moved aside


@pytest.mark.parametrize('tool', SWITCHES)
def test_switch_does_not_restart_when_the_cancel_fails(world, tool):
    argv, launch, record, state_dir = queued(world, tool)
    before = record.read_bytes()

    def run(command, **kwargs):
        out = 'dry-run: not launching ScaleTrain job\n' if command[-1] == '--dry-run' else 'Result: False\n'
        return subprocess.CompletedProcess(command, 0, out, '')
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(subprocess, 'run', run)
        with pytest.raises(AssertionError, match='Result: False'):
            world.step(tool, *argv, *LAUNCH)
    assert record.read_bytes() == before and not world.supervisors and (state_dir / 'STOP').exists() and (state_dir / 'state.json').exists()


@pytest.mark.parametrize('tool', SWITCHES)
def test_switch_takes_the_authorization_before_its_targets_too(world, tool):
    argv, launch, record, state_dir = queued(world, tool)
    world.step(tool, *LAUNCH, *argv)
    switch = read(record)['pool_history'][-1]
    assert read(record)['launch_argv'] == launch and switch['authorization'] == 'single case'
    assert [c['argv'] for c in world.commands] == [launch + ['--dry-run'], ['scale-train', 'cancel', 'job', switch['cancelled_job']]]
    assert len(world.supervisors) == 1


def test_eval_switch_refuses_a_job_that_is_not_queued(world):
    argv, launch, record, batch = queued(world, 'eval_switch')
    world.state(batch, 'RUNNING', job_id='job-1')
    before = tree(world)
    with pytest.raises(AssertionError, match='RUNNING'):
        world.step('eval_switch', *argv, *LAUNCH)
    assert tree(world) == before and not world.commands and not world.supervisors


def test_new_plans_use_the_tracked_supervisor_wrapper_by_default(world, monkeypatch):
    monkeypatch.delenv('QWEN3_V2_SUPERVISOR')
    plan = read(dry_dir(world.step('prepare_rule', '--group', 'r4')) / 'plan-rule-r4.json')
    assert plan['supervisor_argv'][:2] == [SDK, str(V2 / 'supervise_with_proxy.py')]
    assert plan['doc'].startswith('Plan and launch the x32 evals of the paper-rule checkpoints') and plan['rule_doc'] == RULE_MODULE.__doc__


def test_plan_dirs_defaults_and_overrides(monkeypatch, tmp_path):
    for key in [k for k in os.environ if k.startswith('QWEN3_V2_')]:
        monkeypatch.delenv(key)
    monkeypatch.setenv('AWS_PROFILE', 'mine')
    P = load(V2 / 'plan_dirs.py', 'qwen3_v2_plan_dirs_default')
    assert (P.ROOT, P.SUP, P.S3) == (REPO, REPO / '.scale_train_supervisors', S3)
    assert (P.PYTHON, P.SUPERVISOR) == (str(REPO / '.venv/bin/python'), str(V2 / 'supervise_with_proxy.py'))
    assert (P.LAUNCHER, P.MANIFEST_CHECKER) == tuple(str(REPO / 'rl-distill-scripts/scale_train' / n) for n in ('launch_st_job.py', 'qwen3_eval_manifest.py'))
    assert Path(P.LAUNCHER).exists() and Path(P.MANIFEST_CHECKER).exists() and Path(P.SUPERVISOR).exists()
    assert P.SDK_PYTHON == str(Path.home() / '.local/pipx/venvs/scaletrain-cli/bin/python')
    assert P.plan_dir('rule_evals') == REPO / '.scale_train_supervisors' / RULE and P.s3_prefix('opd') == f'{S3}/{OPD}'
    assert P.WHEEL.startswith(f'{S3}/code/wheels/') and re.fullmatch(r'[0-9a-f]{64}', P.WHEEL.split('/')[-2])
    env = P.supervisor_env()
    assert 'AWS_PROFILE' not in env and env['AWS_REGION'] == env['AWS_DEFAULT_REGION'] == 'us-west-2' and env['PATH'] == os.environ['PATH']

    monkeypatch.setenv('QWEN3_V2_REPO_ROOT', str(tmp_path))
    monkeypatch.setenv('QWEN3_V2_SUPERVISORS_ROOT', str(tmp_path / 'plans'))
    monkeypatch.setenv('QWEN3_V2_S3_ROOT', 's3://bucket/root')
    monkeypatch.setenv('QWEN3_V2_OPD_DIR', str(tmp_path / 'elsewhere'))
    monkeypatch.setenv('QWEN3_V2_OPD_EVALS_S3', 's3://bucket/evals')
    P = load(V2 / 'plan_dirs.py', 'qwen3_v2_plan_dirs_override')
    assert (P.ROOT, P.SUP, P.DOTENV) == (tmp_path, tmp_path / 'plans', str(tmp_path / '.env'))
    assert P.plan_dir('opd') == tmp_path / 'elsewhere' and P.plan_dir('r4') == tmp_path / 'plans' / R4
    assert P.s3_prefix('opd_evals') == 's3://bucket/evals' and P.s3_prefix('r3') == f's3://bucket/root/{R3}'
    assert P.WHEEL.startswith('s3://bucket/root/code/wheels/')


@contextlib.contextmanager
def own_run_board():
    """The tracked run board imported anew inside the block and dropped after it: qwen3_v2/run_board.py configures it for the
    TIS board, and the run-board tests hold the same modules."""
    def modules():
        return [name for name in sys.modules if name.split('.')[0] == 'analysis']
    held = {name: sys.modules.pop(name) for name in modules()}
    try:
        yield
    finally:
        for name in modules():
            del sys.modules[name]
        sys.modules.update(held)


def test_run_board_adapter_reads_curves_through_the_tracked_run_board(tmp_path, monkeypatch):
    """qwen3_v2/run_board.py against rl-distill-scripts/analysis/run_board itself: a plan directory with one run and a pod log."""
    rid = 'q3-4b-v2tis-extreme-mb64-g16-s43'
    line = ('step:{step} - response_length/mean:400.0 - prompt_length/mean:100.0 - train/reward_group/total/count:8.0'
            ' - train/reward_group/mixed/count:3.0 - train/num_responses_all_generated:128.0 - val-core/math/acc/mean@16:{val}')
    run_dir = tmp_path / 'plans' / SEEDS / 'runs' / rid
    (run_dir / 'pod-logs').mkdir(parents=True)
    write(run_dir / 'run.json', {'difficulty': 'extreme', 'optimizer_response_batch': 64, 'gpus': 8, 'allow_borrowing': False})
    write(run_dir / 'state.json', {'status': 'COMPLETED_RECEIPTS'})
    (run_dir / 'pod-logs/pod.log').write_text(line.format(step=50, val=0.25) + '\n' + line.format(step=100, val=0.5) + '\n')
    opd_dir = tmp_path / 'plans' / OPD
    write(opd_dir / 'opd_plan.json', {'runs': [{'id': 'q3-opdr-x', 'teacher_run': rid, 'difficulty': 'extreme', 'student': 'Qwen/Qwen3-1.7B-Base',
                                               'gpus': 2, 'run_dir': str(opd_dir / 'opd-runs/q3-opdr-x')}]})
    (opd_dir / 'opd-runs/q3-opdr-x/pod-logs').mkdir(parents=True)
    write(opd_dir / 'opd-runs/q3-opdr-x/state.json', {'status': 'COMPLETED_RECEIPTS'})
    (opd_dir / 'opd-runs/q3-opdr-x/pod-logs/pod.log').write_text(line.format(step=5, val=0.125) + '\n')

    saved = list(sys.path)
    monkeypatch.setenv('QWEN3_V2_REPO_ROOT', str(tmp_path))
    monkeypatch.setenv('QWEN3_V2_SUPERVISORS_ROOT', str(tmp_path / 'plans'))
    monkeypatch.setenv('QWEN3_V2_BOARD_CACHE_DIR', str(tmp_path / 'cache'))
    try:
        for name in LOCAL_MODULES:
            sys.modules.pop(name, None)
        sys.path.insert(0, str(V2))
        with own_run_board():
            import run_board
            runs = run_board.sweep_runs(tmp_path / 'plans' / SEEDS)
            opd = run_board.opd_runs(opd_dir)
    finally:
        sys.path[:] = saved
        for name in LOCAL_MODULES:
            sys.modules.pop(name, None)
    assert list(runs) == [rid] and runs[rid]['status'] == 'COMPLETED_RECEIPTS'
    assert dict(runs[rid]['val']) == {50: 0.25, 100: 0.5}
    assert set(runs[rid]['cum']) == set(range(1, 101)) and 0 < runs[rid]['cum'][50] < runs[rid]['cum'][100]
    assert RULE_MODULE.steps(dict(runs[rid]['val']), 0) == [100]
    assert (opd['q3-opdr-x']['band'], opd['q3-opdr-x']['status'], dict(opd['q3-opdr-x']['val'])) == ('extreme', 'COMPLETED_RECEIPTS', {5: 0.125})
    assert (tmp_path / 'cache').is_dir() and not list((tmp_path / 'cache').iterdir())   # the cache directory is created; the cache is read, never written


@pytest.fixture
def real_board_world(tmp_path):
    """A world whose tools read curves through qwen3_v2/run_board.py and the tracked run board, from pod logs."""
    w = World(tmp_path, real_board=True)
    with own_run_board(), w.patched():
        yield w


def test_rule_and_opd_plans_through_the_tracked_run_board(played, real_board_world):
    """The scenario's rule-eval and OPD dry plans again without the board stub: same checkpoints and same run records. Only the
    FLOPs differ; the stub invents them, the run board computes them from the pod-log rows."""
    w = real_board_world
    dry = dry_dir(w.step('prepare_rule', '--group', 'r4'))
    w.step('launch_opd')
    plan, stub_plan = w.norm(read(dry / 'plan-rule-r4.json')), at(played, 'rule r4 launch', f'{RULE}/plan-rule-r4.json')
    assert len(plan['candidates']) == 30 and [c['flops'] for c in plan['candidates']] == [c['step'] * STEP_FLOPS[c['size']] for c in plan['candidates']]

    def without_flops(p):   # and without what the scenario's launch added
        return dict({k: v for k, v in p.items() if k not in LAUNCH_FIELDS}, candidates=[{k: v for k, v in c.items() if k != 'flops'} for c in p['candidates']])
    assert without_flops(plan) == without_flops(stub_plan)
    assert read(dry / 'tasks-rule-r4.json') == at(played, 'rule r4 launch', f'{RULE}/tasks-rule-r4.json')
    files = w.snapshot()['files']
    opd, stub_opd = ({rel: body for rel, body in shot.items() if rel.startswith(f'{OPD}/opd-runs/')} for shot in (files, played[1]['opd dry']['files']))
    assert opd == stub_opd and len([rel for rel in opd if rel.endswith('/run.json')]) == 28
    assert (w.root / 'board-cache').is_dir() and not list((w.root / 'board-cache').iterdir())


def test_rule_evals_of_the_8b_run_are_planned(real_board_world):
    w = real_board_world
    w.step('prepare_rl_8b_extreme')
    w.finish(X8B, X8B_RUN, 400)
    # an archived first attempt in runs/: a directory with a run.json that is not a run of the plan
    shutil.copytree(w.sup / X8B / 'runs' / X8B_RUN, w.sup / X8B / 'runs/attempt1-fp32-lmhead-20261203T152419Z')
    tag = f'rule-extra-{X8B_RUN}'
    dry = dry_dir(w.step('prepare_rule', '--group', 'extra', '--run-dir', str(w.sup / X8B), '--only', X8B_RUN, '--tag', tag))
    plan = read(dry / f'plan-{tag}.json')
    assert [(c['run_id'], c['size'], c['mb'], c['step'], c['flops'], c['optimal']) for c in plan['candidates']] == [
        (X8B_RUN, '8b', 32, step, step * STEP_FLOPS['8b'], step == 400) for step in (100, 200, 400)]
    assert plan['n_tasks'] == 3 and [t['training_id'] for t in read(dry / f'tasks-{tag}.json')['tasks']] == [X8B_RUN] * 3


def test_plot_seeds_draws_the_reruns_against_seed_42(world, tmp_path):
    pytest.importorskip('matplotlib')   # .venv has matplotlib, .venv-gemma4 does not
    world.step('prepare_rl_extreme_seeds')
    world.finish(SEEDS, S43, 300)   # one rerun with a curve; the other three have no data yet
    out = tmp_path / 'seeds.png'
    assert world.step('plot_seeds', str(out)) == f'wrote {out}\n'
    assert out.read_bytes().startswith(b'\x89PNG') and not world.supervisors


def test_tools_do_nothing_at_import(world):
    """Importing a module of the folder starts no process, opens no S3 client and writes no file; scripts act under a main guard."""
    before = sorted(str(p) for p in world.root.rglob('*'))
    saved = list(sys.path)
    try:
        sys.path.insert(0, str(V2))
        for name in LOCAL_MODULES:
            sys.modules.pop(name, None)
        for path in sorted(V2.glob('*.py')):
            if path.stem != 'supervise_with_proxy':   # needs the ScaleTrain SDK: test_rl_distill_qwen3_v2_supervisor.py
                load(path)
            if path.stem not in ('plan_dirs', 'eval_common', 'opd_recipe', 'rule', 'run_board'):
                assert "\nif __name__ == '__main__':\n" in path.read_text(), path.name
    finally:
        sys.path[:] = saved
        for name in LOCAL_MODULES:
            sys.modules.pop(name, None)
    assert not world.raw_commands and not world.supervisors and not world.profiles
    assert sorted(str(p) for p in world.root.rglob('*')) == before
