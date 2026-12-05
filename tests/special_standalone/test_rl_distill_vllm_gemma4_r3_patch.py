from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


_SCRIPT = Path(__file__).parents[2] / "rl-distill-scripts/patch_vllm_gemma4_r3.py"
_SPEC = importlib.util.spec_from_file_location("patch_vllm_gemma4_r3", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def _source(top_k_line: str) -> str:
    return f"""logger.info(
            hf_config.num_hidden_layers,
            {top_k_line},
            self.routed_experts_by_slot.dtype.name,
        )
"""


def test_patch_replaces_gemma4_incompatible_logger_attribute(tmp_path: Path) -> None:
    target = tmp_path / "routed_experts_capturer.py"
    target.write_text(_source("hf_config.num_experts_per_tok"))

    assert _MODULE.patch_file(target) == "patched"
    assert "num_experts_per_tok," in target.read_text()
    assert "hf_config.num_experts_per_tok" not in target.read_text()
    assert _MODULE.patch_file(target) == "already-patched"


def test_patch_fails_closed_on_unrecognized_source(tmp_path: Path) -> None:
    target = tmp_path / "routed_experts_capturer.py"
    target.write_text(_source("hf_config.some_future_name"))

    with pytest.raises(RuntimeError, match="unexpected routed_experts_capturer source"):
        _MODULE.patch_file(target)
