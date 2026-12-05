"""Shared by the x32 eval planners (prepare_rule.py, prepare_opd_evals.py): the two run groups with their dataset pin and eval
code archive, the eval protocol, and S3 helpers.

One eval job covers one dataset pin, so every batch belongs to one group:
  r4: bands easy + extreme     (revision 252cb245, archive qwen3-v2-eval32-4band-c84189e5)
  r3: bands hard + very_hard   (paper Medium + Hard; revision c958fae5, archive qwen3-v2-eval32-275d89d1)
Protocol: 300 validation questions x 32 samples, temperature 1, strict boxed grading, own-sample NLL, EVAL_TP=1."""
import functools
import json
from pathlib import Path

import plan_dirs as P

V2_REPO = 'JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2'
V2_REVISION = 'c958fae5adcca989ce6e6eefbe033dc89b2ee12d'
V2_REVISION_BANDS = ('easy', 'medium', 'hard', 'very_hard')
EVAL_S3 = P.s3_prefix('rule_evals')
# bands: board name -> dataset band id. manifest_bands: bands whose validation sha256 the manifest pins (None = V2_REVISION_BANDS).
GROUPS = {
    'r4': dict(bands={'easy': 'easy', 'extreme': 'extreme'}, runs=P.plan_dir('r4') / 'runs',
               revision='252cb24579c9c9b385a150e32b4b0ce5998531cb', manifest_bands=('easy', 'medium', 'hard', 'extreme'),
               code=f'{P.S3}/code/qwen3-v2-eval32-4band-c84189e500b27ab30f62d44905cec551bb5732df3353703bb2f3bb3901eb42a2.tar.gz'),
    'r3': dict(bands={'medium': 'hard', 'hard': 'very_hard'}, runs=P.plan_dir('r3') / 'runs',
               revision=V2_REVISION, manifest_bands=None,
               code=f'{P.S3}/code/qwen3-v2-eval32-275d89d197ce58483d1892b2a165ebc75acfc0a9d3e721a5ab7dc516ea4914a6.tar.gz'),
}
OLD_EVAL_DIRS = [P.plan_dir('r3_top5'), P.plan_dir('r4_top5')]
# Protocol block of the eval manifest; the planners add dataset_repo, dataset_revision, validation_sha256 and interpretation.
PROTOCOL = {
    'append_boxed_instruction': True,
    'boxed_instruction': 'Please reason step by step, and put your final answer within \\boxed{}.',
    'diagnostics': ['mean accuracy', 'pass@k', 'own-sample NLL', 'mean response length', 'truncation fraction'],
    'grader': 'strict boxed math_verify from the pinned evaluator',
    'max_model_len': 12288, 'max_prompt_tokens': 4096, 'max_response_tokens': 8192,
    'nll_samples_per_question': 8, 'own_sample_nll': True, 'pass_at_k': [1, 2, 4, 8, 16, 32],
    'questions': 300, 'samples_per_question': 32, 'sampling_seed': 42, 'split': '<difficulty>/validation.parquet',
    'stop_strings': ['<|im_end|>', '\nHuman:', '\nuser\n'], 'stop_token_ids': [151645, 151643, 151644],
    'temperature': 1.0, 'template': 'rl-distill-scripts/data/qwen3_base_native_chat.jinja', 'top_k': -1, 'top_p': 1.0,
}
now = P.now


def split(uri): return uri[5:].split('/', 1)


@functools.lru_cache(maxsize=None)
def s3():
    from botocore.config import Config
    return P.s3_client(config=Config(connect_timeout=10, read_timeout=60, retries={'max_attempts': 3}))


def s3_exists(uri):
    b, k = split(uri)
    try:
        s3().head_object(Bucket=b, Key=k); return True
    except s3().exceptions.ClientError:
        return False


def existing_grades(root):
    """Keys of the grades.json objects under one eval root."""
    b, prefix = split(root)
    keys = set()
    for page in s3().get_paginator('list_objects_v2').paginate(Bucket=b, Prefix=prefix + '/'):
        keys |= {o['Key'] for o in page.get('Contents', []) if o['Key'].endswith('/grades.json')}
    return keys


def validation_sha256():
    from huggingface_hub import hf_hub_download
    m = json.loads(Path(hf_hub_download(V2_REPO, 'manifest.json', repo_type='dataset', revision=V2_REVISION)).read_text())
    return {b: m['files'][b]['validation']['sha256'] for b in V2_REVISION_BANDS}
