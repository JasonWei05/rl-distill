"""The eval index (rl-distill-scripts/scale_train/qwen3_v2/eval_index): copies of the x32-eval plan files, run -> checkpoints ->
summary_uri. Checks that the copies are well formed, hold no secret or home path, agree with the tables of their README and,
for the rule plans, list exactly the checkpoints the paper's rule (rule.py) gives."""
import importlib.util
import json
from pathlib import Path
import re

import pytest

V2 = Path(__file__).resolve().parents[2] / 'rl-distill-scripts/scale_train/qwen3_v2'
INDEX = V2 / 'eval_index'
FILES = sorted(INDEX.glob('*/*.json'))
RULE_PLANS = [p for p in FILES if p.name.startswith('plan-rule-')]
SECRET = re.compile(r'hf_[A-Za-z0-9]{20,}|wandb_v1_|AKIA|sk-[A-Za-z0-9]{8}|ghp_|PRIVATE KEY')
ENV_KEYS = {'SCALE_CLUSTER', 'EVAL_N', 'EVAL_S3', 'EVAL_TP', 'EVAL_OWN_NLL', 'EVAL_TASK_MANIFEST_S3_URI', 'EVAL_TASK_MANIFEST_SHA256',
            'WANDB_ENTITY', 'WANDB_PROJECT', 'WANDB_ORG', 'GEMMA4_VLLM_WHEEL_S3_URI', 'GEMMA4_VLLM_WHEEL_SHA256'}
EVAL_ROOT = {'rule_evals': 's3://scale-ml/genai/rl-distill/qwen3-v2-tis-pareto-eval32-20261201',
             'opd_evals': 's3://scale-ml/genai/rl-distill/qwen3-v2-tis-opdrule-eval32-20261202'}

SPEC = importlib.util.spec_from_file_location('qwen3_v2_rule', V2 / 'rule.py')
rule = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rule)


def checkpoints(plan):
    """[(run id, band, candidate)] of a rule plan (candidates[]) or an OPD-evals plan (runs[].candidates[])."""
    if 'candidates' in plan:
        return [(c['run_id'], c['band'], c) for c in plan['candidates']]
    return [(r['run_id'], r['band'], c) for r in plan['runs'] for c in r['candidates']]


def readme_rows():
    """{folder/file: cells} of the per-file tables of the README."""
    rows, folder = {}, None
    for line in (INDEX / 'README.md').read_text().splitlines():
        if line.startswith('## '):
            folder = line.split()[1].rstrip('/')
        elif line.startswith('| `plan-'):
            cells = [c.strip() for c in line.strip('|').split('|')]
            rows[f"{folder}/{cells[0].strip('`')}"] = cells[1:]
    return rows


def test_the_index_has_the_two_folders_and_only_plan_files():
    assert sorted(p.name for p in INDEX.iterdir()) == ['README.md', 'opd_evals', 'rule_evals']
    assert RULE_PLANS == sorted((INDEX / 'rule_evals').iterdir())
    batches = sorted(int(re.fullmatch(r'plan-b(\d+)\.json', p.name).group(1)) for p in (INDEX / 'opd_evals').iterdir())
    assert batches == list(range(1, len(batches) + 1))


@pytest.mark.parametrize('path', FILES, ids=lambda p: f'{p.parent.name}/{p.stem}')
def test_a_plan_maps_every_checkpoint_to_its_summary(path):
    plan = json.loads(path.read_text())
    assert plan['eval_root'] == EVAL_ROOT[path.parent.name] and plan['status'] == 'SUPERVISOR_STARTED' and plan['launched_at']
    listed = checkpoints(plan)
    names = [c['name'] for _, _, c in listed]
    assert names and len(set(names)) == len(names)
    here = 0
    for run_id, band, c in listed:
        assert c['name'] == f"{run_id}-s{c['step']}".lower() and 0 <= c['validation'] <= 1
        root, name, summary_band, leaf = c['summary_uri'].rsplit('/', 3)
        assert root.startswith('s3://scale-ml/genai/rl-distill/qwen3-v2-tis-') and (summary_band, leaf) == (band, 'summary.json')
        here += root == plan['eval_root']
        if root == plan['eval_root']:
            assert name == c['name']
    assert plan['n_tasks'] <= here                          # a task writes under this plan's eval root; the rest is reused
    assert plan['manifest_s3_uri'] == f"{plan['eval_root']}/manifests/tasks-{plan['manifest_sha256']}.json"
    assert re.fullmatch(r'[0-9a-f]{64}', plan['manifest_sha256'])


@pytest.mark.parametrize('path', FILES, ids=lambda p: f'{p.parent.name}/{p.stem}')
def test_a_plan_holds_no_secret_and_no_home_path(path):
    text = path.read_text()
    assert not SECRET.search(text) and '/mnt/efs' not in text and '/home/' not in text
    plan = json.loads(text)
    launch, supervisor = plan['launch_argv'], plan['supervisor_argv']
    assert {kv.split('=', 1)[0] for kv in launch[launch.index('--env-vars') + 1].split(',')} == ENV_KEYS
    assert launch[launch.index('--dotenv') + 1] == '<repo>/.env'            # the credentials file is named, never included
    assert supervisor[supervisor.index('--') + 1:] == launch
    assert launch[1] == '<repo>/rl-distill-scripts/scale_train/launch_st_job.py' and supervisor[0].startswith('<home>/')


@pytest.mark.parametrize('path', RULE_PLANS, ids=lambda p: p.stem)
def test_rule_plans_list_the_rule_checkpoints(path):
    plan = json.loads(path.read_text())
    runs = {}
    for run_id, _, c in checkpoints(plan):
        runs.setdefault(run_id, []).append(c)
    assert plan['rule'] is True and plan['grid'] == 50 and plan['rule_doc'] == rule.__doc__
    for run_id, listed in runs.items():
        size, mb = listed[0]['size'], listed[0]['mb']
        rank = rule.MBS[size].index(mb) if plan['group'] in ('r3', 'r4') else 0     # seed reruns and the smallest rung: START 100
        assert run_id.endswith('-g16-s42') or plan['group'] == 'seeds'
        best = listed[-1]['step']
        assert [c['step'] for c in listed] == rule.steps({best: 1.0}, rank) and best % 50 == 0
        assert [c['optimal'] for c in listed] == [False] * (len(listed) - 1) + [True]
        assert listed[-1]['validation'] == max(c['validation'] for c in listed)
    if plan['group'] in ('r3', 'r4'):
        bands = {'r3': ('hard', 'very_hard'), 'r4': ('easy', 'extreme')}[plan['group']]
        assert sorted(runs) == sorted(f'q3-{size}-v2tis-{band}-mb{mb}-g16-s42' for size in rule.MBS for mb in rule.MBS[size] for band in bands)
    assert plan['n_reused'] == len(checkpoints(plan)) - plan['n_tasks']


def test_opd_plans_take_at_most_three_checkpoints_per_student_best_first():
    students = set()
    for path in sorted((INDEX / 'opd_evals').glob('*.json')):
        plan = json.loads(path.read_text())
        assert plan['k'] == 3 and plan['group'] in ('r3', 'r4')
        for r in plan['runs']:
            order = [(-c['validation'], c['step']) for c in r['candidates']]
            assert 1 <= len(order) <= 3 and order == sorted(order) and r['best_step'] == r['candidates'][0]['step']
            assert r['band'] in {'r3': ('hard', 'very_hard'), 'r4': ('easy', 'extreme')}[plan['group']]
            assert r['run_id'] not in students                              # one batch per student
            students.add(r['run_id'])


def test_the_readme_tables_agree_with_the_files():
    rows = readme_rows()
    assert sorted(rows) == sorted(f'{p.parent.name}/{p.name}' for p in FILES)
    for path in FILES:
        plan = json.loads(path.read_text())
        listed = checkpoints(plan)
        pool = 'borrowing' if '--allow-borrowing' in plan['launch_argv'] else 'dedicated'
        if plan.get('pool_history'):
            pool += f" (moved {len(plan['pool_history'])}x)"
        expected = [plan['group'], str(len({run_id for run_id, _, _ in listed})), str(len(listed)), str(plan['n_tasks']),
                    plan['launched_at'][:16].replace('T', ' '), pool]
        assert rows[f'{path.parent.name}/{path.name}'][1:7] == expected, path.name
