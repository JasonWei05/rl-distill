import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("qwen3_eval_manifest", ROOT / "rl-distill-scripts/scale_train/qwen3_eval_manifest.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
SOURCE = "s3:s3://scale-ml/genai/rl-distill/run/global_step_100/actor/huggingface"


def write_manifest(tmp_path, tasks):
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps({"schema_version": 1, "tasks": tasks}))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_fixed_rl_and_offpolicy_exports_and_base_revisions(tmp_path):
    rows = [
        {"name": "rl-easy-s100", "band": "easy", "source": SOURCE},
        {"name": "init", "band": "medium", "source": SOURCE.replace("/actor/", "/")},
        {"name": "base", "band": "hard", "source": "hf:Qwen/Qwen3-1.7B-Base@ea980cb0a6c2ae4b936e82123acc929f1cec04c1"},
    ]
    tasks = MODULE.load_tasks(*write_manifest(tmp_path, rows))
    assert len(tasks) == 3
    assert tasks[0].split() == ["rl-easy-s100", "easy", SOURCE]


@pytest.mark.parametrize("source", [
    "s3:s3://scale-ml/run/best_hf", "hf:Qwen/Qwen3-1.7B-Base@main",
    SOURCE + " extra", SOURCE + ",EVIL=yes",
])
def test_reject_mutable_or_malformed_sources(tmp_path, source):
    with pytest.raises(ValueError):
        MODULE.load_tasks(*write_manifest(tmp_path, [{"name": "rl-easy", "band": "easy", "source": source}]))


def test_reject_duplicate_output_and_changed_manifest(tmp_path):
    row = {"name": "rl-easy", "band": "easy", "source": SOURCE}
    with pytest.raises(ValueError, match="duplicate"):
        MODULE.load_tasks(*write_manifest(tmp_path, [row, row]))
    path, sha = write_manifest(tmp_path, [row])
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="SHA-256"):
        MODULE.load_tasks(path, sha)


def write_protocol_manifest(tmp_path, protocol, band='very_hard'):
    path = tmp_path / 'tasks.json'
    path.write_text(json.dumps({'schema_version': 1, 'protocol': protocol,
        'tasks': [{'name': 'rl-best', 'band': band, 'source': SOURCE}]}))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_very_hard_uses_revised_zero8_validation_and_verifies_download(tmp_path):
    validation = tmp_path / 'validation.parquet'
    validation.write_bytes(b'raw 300-question validation fixture')
    digest = hashlib.sha256(validation.read_bytes()).hexdigest()
    args = write_protocol_manifest(tmp_path, {'dataset_revision': MODULE.ZERO8_REVISION,
        'validation_sha256': {'very_hard': digest}})
    assert MODULE.load_tasks(*args) == [f'rl-best very_hard {SOURCE}']
    assert MODULE.dataset_revision(*args) == MODULE.ZERO8_REVISION
    MODULE.check_validation_file(*args, 'very_hard', validation)
    validation.write_bytes(b'wrong split or retired very-hard data')
    with pytest.raises(ValueError, match='SHA-256'):
        MODULE.check_validation_file(*args, 'very_hard', validation)
    with pytest.raises(ValueError, match='absent'):
        MODULE.check_validation_file(*args, 'hard', validation)


@pytest.mark.parametrize('protocol', [
    {}, {'dataset_revision': MODULE.ORIGINAL_REVISION},
    {'dataset_revision': 'main'},
    {'dataset_revision': MODULE.ZERO8_REVISION},
    {'dataset_revision': MODULE.ZERO8_REVISION, 'validation_sha256': {'very_hard': 'invalid'}},
    {'dataset_revision': MODULE.ZERO8_REVISION, 'validation_sha256': {'very_hard': 'a' * 64}, 'split': '<difficulty>/train.parquet'},
    {'dataset_revision': MODULE.ZERO8_REVISION, 'validation_sha256': {'very_hard': 'a' * 64}, 'dataset_repo': 'wrong/dataset'},
])
def test_reject_retired_or_unbound_very_hard_data(tmp_path, protocol):
    with pytest.raises(ValueError):
        MODULE.load_tasks(*write_protocol_manifest(tmp_path, protocol))


def test_original_difficulties_keep_original_revision_without_protocol(tmp_path):
    args = write_manifest(tmp_path, [{'name': 'rl-easy', 'band': 'easy', 'source': SOURCE}])
    assert MODULE.dataset_revision(*args) == MODULE.ORIGINAL_REVISION


def write_v2_manifest(tmp_path, revision, band, validation_sha256):
    return write_protocol_manifest(tmp_path, {'dataset_repo': MODULE.V2_REPO, 'dataset_revision': revision,
        'validation_sha256': validation_sha256}, band=band)


# The three approved v2 pins, each with the band it added.
@pytest.mark.parametrize('revision,band', [
    ('c958fae5adcca989ce6e6eefbe033dc89b2ee12d', 'hard'),
    ('252cb24579c9c9b385a150e32b4b0ce5998531cb', 'extreme'),
    ('7ee29444b01c700dc6e846abc74fe1561b6b8dba', 'veryhard'),
])
def test_v2_pins_are_approved_and_verify_the_validation_download(tmp_path, revision, band):
    validation = tmp_path / 'validation.parquet'
    validation.write_bytes(b'v2 validation fixture')
    args = write_v2_manifest(tmp_path, revision, band, {band: hashlib.sha256(validation.read_bytes()).hexdigest()})
    assert MODULE.load_tasks(*args) == [f'rl-best {band} {SOURCE}']
    assert MODULE.dataset_repo(*args) == MODULE.V2_REPO
    assert MODULE.dataset_revision(*args) == revision
    MODULE.check_validation_file(*args, band, validation)
    validation.write_bytes(b'a different validation file')
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        MODULE.check_validation_file(*args, band, validation)


@pytest.mark.parametrize('protocol,message', [
    ({'dataset_repo': MODULE.V2_REPO, 'dataset_revision': MODULE.V2_5BAND_REVISION}, 'SHA-256 per difficulty'),
    ({'dataset_repo': MODULE.V2_REPO, 'dataset_revision': MODULE.V2_5BAND_REVISION,
      'validation_sha256': {'hard': 'a' * 64}}, 'SHA-256 per difficulty'),
    ({'dataset_repo': MODULE.V2_REPO, 'dataset_revision': MODULE.V2_5BAND_REVISION,
      'validation_sha256': {'extreme': 'invalid'}}, 'SHA-256 per difficulty'),
    ({'dataset_repo': MODULE.V2_REPO, 'dataset_revision': 'main',
      'validation_sha256': {'extreme': 'a' * 64}}, 'unapproved'),
    ({'dataset_repo': MODULE.V2_REPO, 'dataset_revision': MODULE.ZERO8_REVISION,
      'validation_sha256': {'extreme': 'a' * 64}}, 'unapproved'),
    ({'dataset_revision': MODULE.V2_5BAND_REVISION, 'validation_sha256': {'extreme': 'a' * 64}}, 'unapproved'),
])
def test_reject_unpinned_or_mismatched_v2_data(tmp_path, protocol, message):
    with pytest.raises(ValueError, match=message):
        MODULE.load_tasks(*write_protocol_manifest(tmp_path, protocol, band='extreme'))


def test_reject_unknown_band(tmp_path):
    args = write_v2_manifest(tmp_path, MODULE.V2_5BAND_REVISION, 'very-hard', {'very-hard': 'a' * 64})
    with pytest.raises(ValueError, match='invalid task name or difficulty'):
        MODULE.load_tasks(*args)


def test_cli_prints_what_the_eval_run_file_reads(tmp_path, monkeypatch, capsys):
    validation = tmp_path / 'validation.parquet'
    validation.write_bytes(b'v2 validation fixture')
    path, sha = write_v2_manifest(tmp_path, MODULE.V2_5BAND_REVISION, 'veryhard',
                                  {'veryhard': hashlib.sha256(validation.read_bytes()).hexdigest()})

    def run(*flags):
        monkeypatch.setattr('sys.argv', ['qwen3_eval_manifest.py', str(path), '--sha256', sha, *flags])
        MODULE.main()
        return capsys.readouterr().out

    assert run() == f'rl-best veryhard {SOURCE}\n'
    assert run('--dataset-repo') == MODULE.V2_REPO + '\n'
    assert run('--dataset-revision') == MODULE.V2_5BAND_REVISION + '\n'
    assert run('--check-validation', 'veryhard', str(validation)) == ''
    validation.write_bytes(b'a different validation file')
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        run('--check-validation', 'veryhard', str(validation))
