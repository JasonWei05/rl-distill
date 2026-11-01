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
