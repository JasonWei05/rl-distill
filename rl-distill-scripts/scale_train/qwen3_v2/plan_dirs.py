"""Where the Qwen3 v2 TIS tools find the repository, their plan directories and their S3 prefixes, plus the job image and
vLLM wheel every job uses.

Every run family keeps its state (run.json, state.json, plan files, heartbeats, STOP files, pod logs) in one dated plan directory
under the supervisors root, and its checkpoints / artifacts / eval outputs under the S3 prefix of the same name. The tools in this
folder hold no state of their own. Environment overrides (read once, when this module is imported):
  QWEN3_V2_REPO_ROOT         checkout that holds .venv, .env and rl-distill-scripts (default: the checkout of this file)
  QWEN3_V2_SUPERVISORS_ROOT  parent of the plan directories (default: <repo root>/.scale_train_supervisors)
  QWEN3_V2_S3_ROOT           parent of the S3 prefixes and of code/ (default: s3://scale-ml/genai/rl-distill)
  QWEN3_V2_<KEY>_DIR         one plan directory, KEY = an upper-cased key of PLAN_DIRS (e.g. QWEN3_V2_RULE_EVALS_DIR)
  QWEN3_V2_<KEY>_S3          the S3 prefix of that family
  QWEN3_V2_PYTHON            interpreter for repo scripts (default: <repo root>/.venv/bin/python)
  QWEN3_V2_SDK_PYTHON        interpreter with the ScaleTrain SDK; runs the supervisor (default: ~/.local/pipx/venvs/scaletrain-cli/bin/python)
  QWEN3_V2_SUPERVISOR        supervisor entry point written into new supervisor commands (default: supervise_with_proxy.py in this folder)
  QWEN3_V2_AWS_PROFILE       AWS profile of the S3 client (default: ml-worker)
  QWEN3_V2_BOARD_CACHE_DIR   local directory with the run board's parse_cache.json (default: /dev/shm/run-board); created
                             when missing, the cache file is only read
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('QWEN3_V2_REPO_ROOT') or CODE.parents[2])
SUP = Path(os.environ.get('QWEN3_V2_SUPERVISORS_ROOT') or ROOT / '.scale_train_supervisors')
S3 = os.environ.get('QWEN3_V2_S3_ROOT') or 's3://scale-ml/genai/rl-distill'
PYTHON = os.environ.get('QWEN3_V2_PYTHON') or str(ROOT / '.venv/bin/python')
SDK_PYTHON = os.environ.get('QWEN3_V2_SDK_PYTHON') or str(Path.home() / '.local/pipx/venvs/scaletrain-cli/bin/python')
SUPERVISOR = os.environ.get('QWEN3_V2_SUPERVISOR') or str(CODE / 'supervise_with_proxy.py')
LAUNCHER = str(ROOT / 'rl-distill-scripts/scale_train/launch_st_job.py')
MANIFEST_CHECKER = str(ROOT / 'rl-distill-scripts/scale_train/qwen3_eval_manifest.py')
DOTENV = str(ROOT / '.env')
BOARD_CACHE = Path(os.environ.get('QWEN3_V2_BOARD_CACHE_DIR') or '/dev/shm/run-board')
IMAGE = '692474966980.dkr.ecr.us-west-2.amazonaws.com/scale_train/shared/training/tmp:20260829-002920.cd13c11a-e0f3-4f65-a74b-0e0c5d72d58a'
WHEEL = f'{S3}/code/wheels/9e206f370c934a2d4b6b1f05d3d09708d344e05d80260189ef19f60755709431/vllm-0.25.1+cu129-cp38-abi3-manylinux_2_28_x86_64.whl'
PLAN_DIRS = {
    'r3': 'qwen3-v2-tis-r3-20261112',                        # RL, bands `hard` / `very_hard` (paper Medium / Hard), + their OPD runs
    'r4': 'qwen3-v2-tis-r4-20261120',                        # RL, bands `easy` / `extreme`, + their OPD runs
    'seeds': 'qwen3-v2-tis-r4-extreme-seeds-20261201',       # extreme 4B mb64 / 1.7B mb128, data seeds 43 and 44
    'smallrung': 'qwen3-v2-tis-smallrung-20261203',          # 4B mb16 / 1.7B mb32, all four bands
    'extreme_8b': 'qwen3-v2-tis-8b-extreme-20261203',        # Qwen3-8B extreme mb32
    'rule_evals': 'qwen3-v2-tis-pareto-eval32-20261201',     # x32 evals of the rule checkpoints of RL runs
    'opd': 'qwen3-v2-tis-opdrule-20261202',                  # OPD 4B -> 1.7B from the rule teachers
    'opd_evals': 'qwen3-v2-tis-opdrule-eval32-20261202',     # top-3 x32 evals of the OPD students
    'r3_top5': 'qwen3-v2-tis-r3-eval32-topk-20261118',       # earlier top-5 x32 evals whose summaries are reused
    'r4_top5': 'qwen3-v2-tis-r4-eval32-topk-20261120',
}


def plan_dir(key):
    return Path(os.environ.get(f'QWEN3_V2_{key.upper()}_DIR') or SUP / PLAN_DIRS[key])


def s3_prefix(key):
    return os.environ.get(f'QWEN3_V2_{key.upper()}_S3') or f'{S3}/{PLAN_DIRS[key]}'


def s3_client(**kwargs):
    import boto3
    return boto3.Session(profile_name=os.environ.get('QWEN3_V2_AWS_PROFILE') or 'ml-worker').client('s3', region_name='us-west-2', **kwargs)


def supervisor_env():
    """Environment of a detached supervisor: the caller's, without AWS_PROFILE, pinned to us-west-2."""
    return {k: v for k, v in os.environ.items() if k != 'AWS_PROFILE'} | {'AWS_DEFAULT_REGION': 'us-west-2', 'AWS_REGION': 'us-west-2'}


def status(state_dir):
    """Supervisor status of a run or eval-batch directory; '' until its supervisor has written state.json."""
    p = state_dir / 'state.json'
    return json.loads(p.read_text()).get('status', '') if p.exists() else ''


def launched(state_dir, record=None):
    """True when a run or an eval batch is launched: its supervisor has written <state_dir>/state.json, or its record (default
    <state_dir>/run.json; the eval planners pass their plan file) has launched_at. The planners leave it as it is."""
    record = record or state_dir / 'run.json'
    return (state_dir / 'state.json').exists() or (record.exists() and 'launched_at' in json.loads(record.read_text()))


def usage(doc):
    """Print the tool's docstring and exit when -h or --help is on the command line."""
    if {'-h', '--help'} & set(sys.argv[1:]):
        print(doc)
        sys.exit(0)


def positionals():
    """The command line without --launch and without the --authorization TEXT pair."""
    argv = sys.argv[1:]
    if '--authorization' in argv:
        i = argv.index('--authorization')
        del argv[i:i + 2]
    return [a for a in argv if a != '--launch']


def launch_authorization():
    """None without --launch. With it, the text of --authorization, which every launch needs: who approved this launch and
    when. The planners and pool switches record it in what they launch; the watchers pass it on to the planners they start."""
    if '--launch' not in sys.argv:
        return None
    text = sys.argv[sys.argv.index('--authorization') + 1:][:1] if '--authorization' in sys.argv else []
    if not text or not text[0].strip() or text[0].startswith('--'):
        sys.exit('--launch needs --authorization TEXT: who approved this launch and when (it is recorded with the launch)')
    return text[0]


def now():
    return datetime.now(timezone.utc).isoformat()
