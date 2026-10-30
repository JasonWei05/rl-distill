"""The base-matching pipeline must gate training and await every requested eval."""

import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "rl-distill-scripts" / "scale_train"
spec = importlib.util.spec_from_file_location("canary", SCRIPTS / "verify_qwen3_distill_canary.py")
canary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(canary)

GOOD_LOG = (
    "step:1 - train/loss:0.1 - train/grad_norm:2.0 - train/lr:2e-6 - "
    "full_vocab_kl/mean:0.1 - full_vocab_kl/active_tokens:2000 - full_vocab_kl/top_k:128.0\n"
    "step:1 - val/loss:0.09\n"
)


def test_canary_accepts_completed_finite_update():
    assert canary.training_metrics(GOOD_LOG)["val/loss"] == 0.09


@pytest.mark.parametrize("before,after", [
    ("train/loss:0.1", "train/loss:nan"),
    ("train/grad_norm:2.0", "train/grad_norm:0"),
    ("train/lr:2e-6", "train/lr:0"),
    ("full_vocab_kl/active_tokens:2000", "full_vocab_kl/active_tokens:0"),
    ("full_vocab_kl/top_k:128.0", "full_vocab_kl/top_k:64"),
    ("step:1 - val/loss:0.09", "step:0 - val/loss:0.09"),
    ("val/loss:0.09", "val/loss:inf"),
])
def test_canary_rejects_invalid_or_unvalidated_update(before, after):
    with pytest.raises(ValueError):
        canary.training_metrics(GOOD_LOG.replace(before, after))


def test_0p6b_direction_passes_generator_and_training_preflight(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "rl-distill-scripts" / "data"))
    import generate_gemma4_distill_traces as generator
    import preflight_gemma4_distill_training_view as preflight

    direction = "q0p6b_base_all_to_1p7b"
    args = generator.parse_args([
        "--teacher-model", "Qwen/Qwen3-0.6B-Base", "--input-parquet", "train.parquet",
        "--output-dir", "traces", "--direction", direction, "--split", "train",
        "--samples-per-question", "8", "--stop-token-ids", "151645,151643,151644",
        "--restrict-to-tokenizer-vocab",
    ])
    assert args.direction == direction
    assert args.samples_per_question == 8
    semantic = {
        "schema_version": preflight.SCHEMA_VERSION,
        "topk_width": 128,
        "direction": args.direction,
        "teacher": {"model": args.teacher_model},
        "tokenizer": {"sha256": "a" * 64},
        "chat_template": {"sha256": "b" * 64},
        "sampling": {**preflight.source_preflight.EXPECTED_SAMPLING,
                     **preflight.QWEN3_SAMPLING_OVERRIDES},
    }
    index = {
        **semantic,
        "generation_semantic_config": semantic,
        "source_trace": {"generation_config_sha256": preflight.hash_json(semantic)},
    }
    preflight._verify_generation(index, expected_direction=direction)


@pytest.mark.parametrize("teacher,markers", [("q0p6b-base-all", 18), ("q1p7b-base-all", 15), ("q30bm-medium", 4)])
def test_supervisor_pins_code_borrowing_and_complete_eval_matrix(tmp_path, teacher, markers):
    scripts = tmp_path / "rl-distill-scripts" / "scale_train"
    scripts.mkdir(parents=True)
    source = SCRIPTS / "start_qwen3_30bm_to_4b_distill_supervisor.sh"
    target = scripts / source.name
    shutil.copy(source, target)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record = tmp_path / "tmux_args"
    for name, body in {
        "git": "#!/bin/sh\necho 0123456789abcdef\n",
        "tmux": '#!/bin/sh\nprintf "%s\\n" "$@" >> "$TMUX_RECORD"\n',
    }.items():
        path = bin_dir / name
        path.write_text(body)
        path.chmod(0o755)
    env = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "TMUX_RECORD": str(record),
           "TEACHER_SPEC": teacher, "STUDENT": "q1p7b", "GPUS": "4", "ALLOW_BORROWING": "false"}
    subprocess.run(["bash", str(target)], env=env, check=True, capture_output=True, text=True)
    command = record.read_text()
    assert command.count("--completion-marker-s3-uri") == markers
    assert "CODE_REF=0123456789abcdef" in command
    assert "ALLOW_BORROWING=false" in command
    assert "GPUS=4" in command
    if teacher == "q0p6b-base-all":
        assert "/teacher/hard/summary.json" in command
        assert "/step_1000/hard/summary.json" in command
