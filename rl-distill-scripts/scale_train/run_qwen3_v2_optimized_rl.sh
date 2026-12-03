#!/usr/bin/env bash
# Execution-only overrides for the benchmarked Qwen3 v2 sweep.
# The underlying recipe owns data, optimizer batches, checkpoint restore and stopping.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

case "${GEMMA4_MODEL:-}" in
  Qwen/Qwen3-0.6B-Base|Qwen/Qwen3-1.7B-Base|Qwen/Qwen3-4B-Base|Qwen/Qwen3-8B-Base) ;;   # 8B added 2026-12-03 (extreme mb32 TIS run)
  *) echo "This execution profile is restricted to the Qwen3 v2 sweep models." >&2; exit 2 ;;
esac

case "${QWEN_GRADIENT_CHECKPOINTING:-True}" in
  True|False) ;;
  *) echo "QWEN_GRADIENT_CHECKPOINTING must be True or False." >&2; exit 2 ;;
esac

EXECUTION_OVERRIDES=()
case "${QWEN_EXECUTION_MODE:-padded}" in
  padded) ;;
  packed_fused)
    # Keep the production Torch/vLLM stack; add only the tested HF kernel loader.
    export PATH="${HOME}/.local/bin:/root/.local/bin:${PATH}"
    command -v uv >/dev/null 2>&1 || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
    export VENV="${VENV:-/tmp/.venv-gemma4}"
    export GEMMA4_CUDA_VARIANT="${GEMMA4_CUDA_VARIANT:-cu129}"
    if [ ! -x "${VENV}/bin/python" ]; then
      bash rl-distill-scripts/setup_env_gemma4.sh
    fi
    uv pip install --python "${VENV}/bin/python" --no-deps \
      kernels==0.15.2 kernels-data==0.16.2 tomlkit==0.15.2
    export HF_HOME="${HF_HOME:-/tmp/hf_cache}"
    export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
    "${VENV}/bin/python" - <<'PY'
from kernels import get_kernel
kernel = get_kernel(
    "kernels-community/flash-attn2",
    revision="c269cc539ad0c1fc0899abd4b05ecc1303d6c4b1",
)
assert callable(kernel.flash_attn_varlen_func)
print("QWEN_PACKED_ATTENTION_KERNEL_READY", flush=True)
PY
    : "${QWEN_TRAIN_TOKEN_BUDGET:?Set the benchmarked training token budget}"
    : "${QWEN_INFER_TOKEN_BUDGET:?Set the benchmarked inference token budget}"
    EXECUTION_OVERRIDES=(
      actor_rollout_ref.model.use_remove_padding=True
      '++actor_rollout_ref.model.override_config.attn_implementation=kernels-community/flash-attn2@c269cc539ad0c1fc0899abd4b05ecc1303d6c4b1'
      actor_rollout_ref.model.use_fused_kernels=True
      ++actor_rollout_ref.model.fused_kernel_options.impl_backend=triton
      actor_rollout_ref.actor.use_fused_kernels=True
      actor_rollout_ref.actor.use_dynamic_bsz=True
      actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
      actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
      "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${QWEN_TRAIN_TOKEN_BUDGET}"
      "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${QWEN_INFER_TOKEN_BUDGET}"
      "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${QWEN_INFER_TOKEN_BUDGET}"
    )
    ;;
  *) echo "QWEN_EXECUTION_MODE must be padded or packed_fused." >&2; exit 2 ;;
esac

exec bash rl-distill-scripts/scale_train/run_gemma4_pt_deepscaler_4of4strict_rl.sh \
  "actor_rollout_ref.model.enable_gradient_checkpointing=${QWEN_GRADIENT_CHECKPOINTING:-True}" \
  "${EXECUTION_OVERRIDES[@]}" \
  "$@"
