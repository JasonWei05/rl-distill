#!/usr/bin/env bash
# ScaleTrain entrypoint: Gemma 4 PT DeepScaleR DAPO RL (single node, full node's GPUs).
# Same recipe as the gemma-3 deepscaler-4of4-strict runs (GRPO n=16, 12-shot prompt, temp 1.0 val=train,
# SAVE_FREQ=25 + HF push /25, wandb, val_before_train, strict boxed-only grader) BUT:
#   * 20k max response length (recipe default: 20480 resp + 4096 overlong buffer, factor 1.0)
#   * the gemma-4 stack — the baked FSDP2 .venv (torch 2.9 / vllm 0.15.1) CANNOT run gemma-4, so this
#     builds .venv-gemma4 (torch 2.11 cu130 / vllm 0.25.1 / transformers 5.14.1, NO flash-attn) into /tmp
#     at job start (all wheels, no compile) and runs from it. Needs the p5 host driver to support CUDA 13.
#   * gemma-4 deltas: wrap class Gemma4TextDecoderLayer, attn_implementation=sdpa, use_remove_padding=False,
#     rollout.update_weights_bucket_megabytes=8192 (its per-layer embedding table is a single ~4.5GB tensor
#     that overflows the default 2GB FSDP->vLLM weight-sync bucket).
#
# Which model via GEMMA4_MODEL env (google/gemma-4-E2B | google/gemma-4-E4B |
# google/gemma-4-12B | google/gemma-4-26B-A4B | Qwen/Qwen3-30B-A3B-Base | Qwen/Qwen3-8B-Base |
# Qwen/Qwen3-14B-Base | Qwen/Qwen3-4B-Base | Qwen/Qwen3-1.7B-Base). Per-seed via DATA_SEED.
# Qwen3-30B-A3B-Base runs on the same stack and recipe with its own prompt contract: 0-shot native ChatML
# (data/qwen3_base_native_chat.jinja, instruction appended to each problem by the data prep), stops on the
# <|im_end|>/<|im_start|> token ids and the plain-text turn starts "\nHuman:" / "\nuser\n", Qwen3MoeDecoderLayer wrap,
# optional R3 router replay (ROUTER_REPLAY_MODE=R3, verl/models/transformers/qwen3_moe_router_replay.py). Launcher:
# launch_qwen3_30b_a3b_medium_rl.sh.
#
# Launch (E2B, one node, borrowing OFF):
#   python rl-distill-scripts/scale_train/launch_st_job.py --cluster eks --n-instances 1 \
#     --gpus-per-instance 8 --priority high --job-name gemma4-e2b-ds4of4s \
#     --build-config-key train-rl-distill --team egp --product train.enterprise_rlvr \
#     --run-file run_gemma4_pt_deepscaler_4of4strict_rl.sh \
#     --env-vars GEMMA4_MODEL=google/gemma-4-E2B,DATA_SEED=42
#   # E4B: --job-name gemma4-e4b-ds4of4s --env-vars GEMMA4_MODEL=google/gemma-4-E4B,DATA_SEED=42
#   # Validated E2B 8k / configured microbatch-2 path (long samples split to singleton forwards):
#   # --env-vars MAX_RESPONSE_LENGTH=8192,MICRO_BATCH_SIZE_PER_GPU=2,MAX_PADDED_TOKENS_PER_MICROBATCH=4096,FSDP_CPU_OFFLOAD_POLICY=True
#   # NOTE: --run-file is resolved relative to scale_train/ (bare filename), NOT the repo root — a
#   #       repo-root-relative path doubles to .../scale_train/rl-distill-scripts/scale_train/... and 404s.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

GEMMA4_MODEL="${GEMMA4_MODEL:-google/gemma-4-E2B}"
case "${GEMMA4_MODEL}" in
  *E2B*) MODEL_TAG=gemma4-e2b; WRAP_LAYER_CLS_DEFAULT=Gemma4TextDecoderLayer ;;
  *E4B*) MODEL_TAG=gemma4-e4b; WRAP_LAYER_CLS_DEFAULT=Gemma4TextDecoderLayer ;;
  *12B*) MODEL_TAG=gemma4-12b; WRAP_LAYER_CLS_DEFAULT=Gemma4UnifiedTextDecoderLayer ;;
  *26B-A4B*) MODEL_TAG=gemma4-26b-a4b; WRAP_LAYER_CLS_DEFAULT=Gemma4TextDecoderLayer ;;
  Qwen/Qwen3-30B-A3B-Base) MODEL_TAG=qwen3-30b-a3b-base; WRAP_LAYER_CLS_DEFAULT=Qwen3MoeDecoderLayer ;;
  Qwen/Qwen3-4B-Base) MODEL_TAG=qwen3-4b-base; WRAP_LAYER_CLS_DEFAULT=Qwen3DecoderLayer ;;
  Qwen/Qwen3-1.7B-Base) MODEL_TAG=qwen3-1.7b-base; WRAP_LAYER_CLS_DEFAULT=Qwen3DecoderLayer ;;
  Qwen/Qwen3-0.6B-Base) MODEL_TAG=qwen3-0.6b-base; WRAP_LAYER_CLS_DEFAULT=Qwen3DecoderLayer ;;
  Qwen/Qwen3-8B-Base) MODEL_TAG=qwen3-8b-base; WRAP_LAYER_CLS_DEFAULT=Qwen3DecoderLayer ;;
  Qwen/Qwen3-14B-Base) MODEL_TAG=qwen3-14b-base; WRAP_LAYER_CLS_DEFAULT=Qwen3DecoderLayer ;;
  *)
    MODEL_TAG="$(echo "${GEMMA4_MODEL}" | tr '/A-Z' '-a-z')"
    echo "FATAL: unsupported GEMMA4_MODEL=${GEMMA4_MODEL}" >&2
    exit 2
    ;;
esac

WRAP_LAYER_CLS="${WRAP_LAYER_CLS:-${WRAP_LAYER_CLS_DEFAULT}}"
# Prompt contract per model family: chat template, extra stop strings (literal "\n" = newline) and stop token ids.
if [[ "${MODEL_TAG}" == qwen3-* ]]; then   # Qwen3 base family (30B-A3B, 4B, 1.7B): same prompt contract
  CHAT_TEMPLATE_DEFAULT="${PROJECT_ROOT}/rl-distill-scripts/data/qwen3_base_native_chat.jinja"
  ROLLOUT_EXTRA_STOP_DEFAULT='\nHuman:,\nuser\n'
  ROLLOUT_EXTRA_STOP_TOKEN_IDS_DEFAULT=151645,151643,151644   # <|im_end|>, <|endoftext|> (= eos), <|im_start|>
  FSDP2_LOCAL_LOAD_DEFAULT=0   # per-rank local load requires tied embeddings; Qwen3-30B-A3B is untied -> rank-0 broadcast load (4B too)
else
  CHAT_TEMPLATE_DEFAULT="${PROJECT_ROOT}/rl-distill-scripts/data/gemma3_it_fewshot_math.jinja"
  ROLLOUT_EXTRA_STOP_DEFAULT='<end_of_turn>,<start_of_turn>'
  ROLLOUT_EXTRA_STOP_TOKEN_IDS_DEFAULT=
  FSDP2_LOCAL_LOAD_DEFAULT=1
fi

DIFFICULTY_DATASET_SOURCE="${DIFFICULTY_DATASET_SOURCE:-legacy}"
DIFFICULTY_DATASET="${DIFFICULTY_DATASET:-strict4of4}"
if [ "${DIFFICULTY_DATASET_SOURCE}" = qwen3_30b_bands_v2 ]; then
  case "${DIFFICULTY_DATASET}" in
    easy|medium|hard|very_hard|extreme|veryhard)
      DATASET_TAG="qwen30b-v2-${DIFFICULTY_DATASET}"
      TRAIN_BASENAME="deepscaler_qwen3_30b_v2_${DIFFICULTY_DATASET}_train.parquet"
      IN_DIST_VAL_BASENAME="deepscaler_qwen3_30b_v2_${DIFFICULTY_DATASET}_val300_x${VALIDATION_REPEATS:-16}.parquet"
      ;;
    *) echo "FATAL: unsupported v2 difficulty ${DIFFICULTY_DATASET}" >&2; exit 2 ;;
  esac
elif [ "${DIFFICULTY_DATASET_SOURCE}" = qwen3_30b_bands ]; then
  case "${DIFFICULTY_DATASET}" in
    easy|medium|hard|very_hard)
      DATASET_TAG="qwen30b-${DIFFICULTY_DATASET}"
      TRAIN_BASENAME="deepscaler_qwen3_30b_${DIFFICULTY_DATASET}_train.parquet"
      IN_DIST_VAL_BASENAME="deepscaler_qwen3_30b_${DIFFICULTY_DATASET}_val300_x16.parquet"
      ;;
    *)
      echo "FATAL: qwen3_30b_bands requires DIFFICULTY_DATASET=easy, medium, hard, or very_hard; got ${DIFFICULTY_DATASET}" >&2
      exit 2
      ;;
  esac
elif [ "${DIFFICULTY_DATASET_SOURCE}" = gemma4_26b_bands ]; then
  case "${DIFFICULTY_DATASET}" in
    easy|medium|hard)
      DATASET_TAG="gemma26b-${DIFFICULTY_DATASET}"
      TRAIN_BASENAME="deepscaler_gemma4_26b_${DIFFICULTY_DATASET}_train.parquet"
      IN_DIST_VAL_BASENAME="deepscaler_gemma4_26b_${DIFFICULTY_DATASET}_val300_x16.parquet"
      ;;
    *)
      echo "FATAL: gemma4_26b_bands requires DIFFICULTY_DATASET=easy, medium, or hard; got ${DIFFICULTY_DATASET}" >&2
      exit 2
      ;;
  esac
elif [ "${DIFFICULTY_DATASET_SOURCE}" = legacy ]; then
  case "${DIFFICULTY_DATASET}" in
    strict4of4)
      DATASET_TAG=4of4strict
      TRAIN_BASENAME=deepscaler_4of4strict_rl_train.parquet
      IN_DIST_VAL_BASENAME=deepscaler_4of4strict_rl_val200_x16.parquet
      ;;
    easy)
      DATASET_TAG=easy10k
      TRAIN_BASENAME=deepscaler_easy_10k_train.parquet
      IN_DIST_VAL_BASENAME=deepscaler_easy_10k_val500_x16.parquet
      ;;
    medium)
      DATASET_TAG=medium20k
      TRAIN_BASENAME=deepscaler_medium_20k_train.parquet
      IN_DIST_VAL_BASENAME=deepscaler_medium_20k_val500_x16.parquet
      ;;
    *)
      echo "FATAL: legacy DIFFICULTY_DATASET must be strict4of4, easy, or medium; got ${DIFFICULTY_DATASET}" >&2
      exit 2
      ;;
  esac
else
  echo "FATAL: unsupported DIFFICULTY_DATASET_SOURCE=${DIFFICULTY_DATASET_SOURCE}" >&2
  exit 2
fi

SEED="${DATA_SEED:-42}"
RUN_NAME_SUFFIX="${RUN_NAME_SUFFIX:-}"
NORMALIZED_RUN_SUFFIX="${RUN_NAME_SUFFIX:+-${RUN_NAME_SUFFIX}}"
DEFAULT_EXP_NAME="DAPO-${MODEL_TAG}-pt-DeepScaleR-${DATASET_TAG}-seed${SEED}${NORMALIZED_RUN_SUFFIX}"
DEFAULT_HF_PUSH_REPO="JWei05/DAPO-${MODEL_TAG}-PT-DeepScaleR-${DATASET_TAG}-seed${SEED}${NORMALIZED_RUN_SUFFIX}"

# HF_TOKEN / WANDB_API_KEY arrive as forwarded env vars (launch_st_job --dotenv-keys); .env may be absent.
if [ -f .env ]; then set -a; source .env; set +a; fi

# Build the gemma-4 venv into /tmp (local disk, writable) once per pod. All wheels -> ~10 min, no compile.
# uv is baked into the image by setup_env.sh but under root's ~/.local/bin; ensure it's on PATH (install if not).
export PATH="${HOME}/.local/bin:/root/.local/bin:${PATH}"
command -v uv >/dev/null 2>&1 || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="${HOME}/.local/bin:${PATH}"; }
export VENV="${VENV:-/tmp/.venv-gemma4}"
# ScaleTrain p5 fleet has a CUDA 12.8 driver -> cu130 wheels fail ("driver too old, found 12080").
# gemma-4 does NOT need CUDA 13: use the cu129 variant (torch cu129 + vllm 0.25.1+cu129 GitHub wheel),
# which runs on 12.8 drivers via CUDA 12.x minor-version compatibility (the official recipe path is cu129).
export GEMMA4_CUDA_VARIANT="${GEMMA4_CUDA_VARIANT:-cu129}"
if [ ! -x "${VENV}/bin/python" ]; then
  echo "### building ${VENV} via setup_env_gemma4.sh (${GEMMA4_CUDA_VARIANT})"
  VENV="${VENV}" bash rl-distill-scripts/setup_env_gemma4.sh
fi
export PATH="${VENV}/bin:${PATH}"; source "${VENV}/bin/activate"
# Compiled vLLM/torch-inductor kernels invoke `nvcc` by name.  CUDA is
# installed under /usr/local/cuda on both the local p5 devbox and ScaleTrain
# p5 images, but its bin directory is not guaranteed to be on PATH.  A cold,
# isolated compile cache therefore fails before rollout initialization even
# though the compiler itself is present.  Resolve the canonical toolkit path
# and propagate it explicitly to Ray workers below.
if [ -x /usr/local/cuda/bin/nvcc ]; then
  export CUDA_HOME="${CUDA_HOME:-$(readlink -f /usr/local/cuda)}"
elif [ -x /usr/local/cuda-12.9/bin/nvcc ]; then
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
fi
if [ -n "${CUDA_HOME:-}" ] && [ -x "${CUDA_HOME}/bin/nvcc" ]; then
  export PATH="${CUDA_HOME}/bin:${PATH}"
fi
# Hard guard: the reward path imports math_verify inside worker subprocesses and converts import
# errors into silent 0.0 scores (observed: a full run "trained" with every sample scored 0 because
# the venv lacked math-verify). Fail fast instead.
python3 -c "import math_verify" || { echo "FATAL: math-verify missing from ${VENV}"; exit 1; }
echo "MATH_VERIFY_OK"
# cu130 only: nvrtc.so.13 lives in the nvidia cu13 wheel and is off the default load path (cu129's
# nvidia-*-cu12 libs are found via torch's rpaths, no extra path needed).
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"   # always set (set -u; also referenced in a hydra override)
CU13_LIB="${VENV}/lib/python3.12/site-packages/nvidia/cu13/lib"
if [ -d "${CU13_LIB}" ]; then export LD_LIBRARY_PATH="${CU13_LIB}:${LD_LIBRARY_PATH}"; fi

export RAY_DATA_HOME="${RAY_DATA_HOME:-/tmp/verl}"
export DATA_DIR="${DATA_DIR:-${RAY_DATA_HOME}/data}"
export HF_HOME="${HF_HOME:-/tmp/hf_cache}"; export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export WANDB_DIR="${WANDB_DIR:-/tmp/wandb}"; export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/tmp/vllm_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache}"
# ScaleTrain pods on ml-gpu-batch are IPv6-only (pod IP 2602:fb33:...), interface eth0.
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${NETWORK_INTERFACE_NAME:-eth0}}"
# EKS (ml-gpu-batch) pods are IPv6-only; GKE (a3-mega) pods are IPv4 (launch_st_job.py exports SCALE_CLUSTER)
if [ "${SCALE_CLUSTER:-eks}" = gke ]; then export NCCL_SOCKET_FAMILY="${NCCL_SOCKET_FAMILY:-AF_INET}"; else export NCCL_SOCKET_FAMILY="${NCCL_SOCKET_FAMILY:-AF_INET6}"; fi
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${NETWORK_INTERFACE_NAME:-eth0}}"

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  n_gpus="$(awk -F, '{print NF}' <<<"${CUDA_VISIBLE_DEVICES}")"
else
  n_gpus="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
  export CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((n_gpus - 1)))"
fi
if [ "${n_gpus}" -lt 1 ]; then
  echo "FATAL: no visible GPUs" >&2
  exit 2
fi
mkdir -p "${DATA_DIR}"
RUN_SLOT="${RUN_SLOT:-${DATASET_TAG}}"
MICRO_BATCH_SIZE_PER_GPU="${MICRO_BATCH_SIZE_PER_GPU:-1}"
# With padded Gemma 4 forwards, a fixed microbatch can multiply a rare long
# sequence into an OOM-sized logits tensor.  A nonzero ceiling keeps the
# configured microbatch for short samples but emits long samples as singletons.
MAX_PADDED_TOKENS_PER_MICROBATCH="${MAX_PADDED_TOKENS_PER_MICROBATCH:-0}"
# The old-logprob / ref passes have no backward, so they can take a much larger micro-batch than the update
# (E4B sweep 2026-09-18: forward-only 24 seqs / 49k tokens = 39 GiB, 2.7x faster; the update OOMs above 8 / 16k).
INFER_MICRO_BATCH_SIZE_PER_GPU="${INFER_MICRO_BATCH_SIZE_PER_GPU:-${MICRO_BATCH_SIZE_PER_GPU}}"
INFER_MAX_PADDED_TOKENS_PER_MICROBATCH="${INFER_MAX_PADDED_TOKENS_PER_MICROBATCH:-${MAX_PADDED_TOKENS_PER_MICROBATCH}}"
# FSDP2's native CPU offload policy keeps parameter shards, gradients, and Adam
# state on CPU between layer computations.  Unlike manual optimizer offload, it
# also avoids the first-step GPU allocation spike when Adam moments are created.
FSDP_CPU_OFFLOAD_POLICY="${FSDP_CPU_OFFLOAD_POLICY:-False}"
# Gemma 4 checkpoints advertise a 131k native context window.  vLLM sizes its
# minimum KV cache against that value unless max_model_len is explicit, even
# though this recipe only serves prompt+response tokens.  Keep the engine's KV
# requirement aligned with the actual training window.
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-20480}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}"
VLLM_KV_CACHE_MEMORY_BYTES="${VLLM_KV_CACHE_MEMORY_BYTES:-536870912}"
ROLLOUT_ENFORCE_EAGER="${ROLLOUT_ENFORCE_EAGER:-True}"
VERL_SKIP_VLLM_MM_WEIGHT_RELOAD="${VERL_SKIP_VLLM_MM_WEIGHT_RELOAD:-0}"
ROUTER_REPLAY_MODE="${ROUTER_REPLAY_MODE:-disabled}"
# vLLM sleep mode (see the rollout overrides below). Off by default to keep the validated ScaleTrain behavior.
VLLM_SLEEP_MODE="${VLLM_SLEEP_MODE:-False}"
case "${VLLM_SLEEP_MODE,,}" in
  true|1|yes|on) VLLM_SLEEP_MODE=True ;;
  false|0|no|off) VLLM_SLEEP_MODE=False ;;
  *) echo "FATAL: VLLM_SLEEP_MODE must be True or False; got ${VLLM_SLEEP_MODE}" >&2; exit 2 ;;
esac
ROUTER_Z_LOSS_COEF="${ROUTER_Z_LOSS_COEF:-0.0}"
if [ "${ROUTER_Z_LOSS_COEF}" != 0 ] && [ "${ROUTER_Z_LOSS_COEF}" != 0.0 ]; then
  echo "FATAL: Gemma 4 FSDP2 router z-loss is not implemented in this trainer; use ROUTER_Z_LOSS_COEF=0.0" >&2
  exit 2
fi
if [ "${MODEL_TAG}" = gemma4-26b-a4b ]; then
  if [ "${ROUTER_REPLAY_MODE}" != R3 ]; then
    echo "FATAL: Gemma 4 26B-A4B requires ROUTER_REPLAY_MODE=R3 for this sweep" >&2
    exit 2
  fi
  ENABLE_ROLLOUT_ROUTING_REPLAY=True
elif [ "${MODEL_TAG}" = qwen3-30b-a3b-base ] && [ "${ROUTER_REPLAY_MODE}" = R3 ]; then
  ENABLE_ROLLOUT_ROUTING_REPLAY=True   # verl/models/transformers/qwen3_moe_router_replay.py
elif [ "${ROUTER_REPLAY_MODE}" = disabled ]; then
  ENABLE_ROLLOUT_ROUTING_REPLAY=False
else
  echo "FATAL: router replay (R3) is supported only for Gemma 4 26B-A4B and Qwen3-30B-A3B; got ${GEMMA4_MODEL} mode=${ROUTER_REPLAY_MODE}" >&2
  exit 2
fi
# verl defaults VLLM_DISABLE_COMPILE_CACHE=1 in its Ray runtime environment.
# That is pathological for the Gemma 4 compiled-rollout path: every worker
# recompiles instead of reusing the cache, and the four-GPU 8k canary remained
# saturated for tens of minutes.  An explicit driver value removes verl's
# default and is inherited by Ray workers.  Keep eager runs unchanged.
if [ "${ROLLOUT_ENFORCE_EAGER,,}" = "false" ]; then
  export VLLM_DISABLE_COMPILE_CACHE=0
fi
# Use `${name-default}` (not `:-`) so an explicitly empty value can force a
# max-length rollout in memory canaries. Production keeps both stop strings.
VERL_ROLLOUT_EXTRA_STOP="${VERL_ROLLOUT_EXTRA_STOP-${ROLLOUT_EXTRA_STOP_DEFAULT}}"
VERL_ROLLOUT_EXTRA_STOP_TOKEN_IDS="${VERL_ROLLOUT_EXTRA_STOP_TOKEN_IDS-${ROLLOUT_EXTRA_STOP_TOKEN_IDS_DEFAULT}}"

DEFAULT_CKPTS_DIR="${RAY_DATA_HOME}/ckpts/${MODEL_TAG}-deepscaler-${DATASET_TAG}-seed${SEED}${NORMALIZED_RUN_SUFFIX}"
RAY_TEMP_DIR="${RAY_TEMP_DIR:-/tmp/ray_${MODEL_TAG}_${DATASET_TAG}_seed${SEED}_${RUN_SLOT}}"
# Ray appends a long session/socket suffix, while Linux AF_UNIX paths are
# limited to 107 bytes. Preserve uniqueness with a hash when a descriptive
# run slot makes the root too long.
if [ "${#RAY_TEMP_DIR}" -gt 40 ]; then
  RAY_TEMP_HASH="$(printf '%s' "${RAY_TEMP_DIR}" | sha256sum | cut -c1-12)"
  RAY_TEMP_DIR="/tmp/ray_${RAY_TEMP_HASH}"
fi
echo "RAY_TEMP_DIR=${RAY_TEMP_DIR}"
CKPTS_DIR="${CKPTS_DIR:-${DEFAULT_CKPTS_DIR}}"
# Bulk writes (checkpoints, Ray spill, HF cache, datasets) must not land on NFS/EFS -- see assert_local_fs.sh for the
# 2026-09-15 incident.  ALLOW_NFS_CHECKPOINTS=1 downgrades the failure to a warning for tiny smoke runs.
source "${PROJECT_ROOT}/rl-distill-scripts/assert_local_fs.sh"
assert_local_fs CKPTS_DIR="${CKPTS_DIR}" RAY_DATA_HOME="${RAY_DATA_HOME}" DATA_DIR="${DATA_DIR}" HF_HOME="${HF_HOME:-}"
export ROLLING_CHECKPOINT_ENABLED="${ROLLING_CHECKPOINT_ENABLED:-False}"
export ROLLING_CHECKPOINT_FREQ="${ROLLING_CHECKPOINT_FREQ:-1}"
export ASYNC_CHECKPOINT_UPLOAD="${ASYNC_CHECKPOINT_UPLOAD:-False}"   # dapo_ray_trainer: background S3 upload of each checkpoint
case "${ROLLING_CHECKPOINT_ENABLED,,}" in
  1|true|yes|on)
    if [ -z "${FULL_CHECKPOINT_S3_URI:-}" ]; then
      echo "FATAL: ROLLING_CHECKPOINT_ENABLED requires FULL_CHECKPOINT_S3_URI" >&2
      exit 2
    fi
    if ! [[ "${ROLLING_CHECKPOINT_FREQ}" =~ ^[1-9][0-9]*$ ]]; then
      echo "FATAL: ROLLING_CHECKPOINT_FREQ must be a positive integer; got ${ROLLING_CHECKPOINT_FREQ}" >&2
      exit 2
    fi
    ;;
  0|false|no|off|"") ;;
  *)
    echo "FATAL: invalid ROLLING_CHECKPOINT_ENABLED=${ROLLING_CHECKPOINT_ENABLED}" >&2
    exit 2
    ;;
esac

# A borrowing-enabled relaunch can arrive after the terminal checkpoint or one
# of the two durable completion markers was uploaded. Skip only when both the
# full-checkpoint receipt and best-HF marker are valid. Otherwise restore and
# idempotently finish publication without taking an extra optimization step.
if [ -n "${FULL_CHECKPOINT_S3_URI:-}" ]; then
  : "${TOTAL_TRAINING_STEPS:?TOTAL_TRAINING_STEPS is required with FULL_CHECKPOINT_S3_URI}"
  : "${WANDB_RUN_ID:?WANDB_RUN_ID is required with FULL_CHECKPOINT_S3_URI}"
  export WANDB_RESUME="${WANDB_RESUME:-allow}"
  set +e
  "${VENV}/bin/python" rl-distill-scripts/full_checkpoint_s3.py check-completion-max \
    --s3-uri "${FULL_CHECKPOINT_S3_URI}" \
    --max-step "${TOTAL_TRAINING_STEPS}" \
    --expected-world-size "${n_gpus}" \
    --model "${GEMMA4_MODEL}" \
    --difficulty "${DIFFICULTY_DATASET}" \
    --seed "${SEED}" \
    --wandb-run-id "${WANDB_RUN_ID}" \
    --hf-repo "${HF_PUSH_REPO:-${DEFAULT_HF_PUSH_REPO}}"
  completion_rc=$?
  best_hf_rc=3
  if [ -n "${RUN_ARTIFACT_S3_URI:-}" ]; then
    "${VENV}/bin/python" rl-distill-scripts/full_checkpoint_s3.py check-best-hf \
      --s3-uri "${RUN_ARTIFACT_S3_URI}"
    best_hf_rc=$?
  fi
  set -e
  if [ "${completion_rc}" -eq 0 ] && [ "${best_hf_rc}" -eq 0 ]; then
    echo "RUN_ALREADY_COMPLETE s3=${FULL_CHECKPOINT_S3_URI} artifact=${RUN_ARTIFACT_S3_URI}"
    echo "RUN_DONE rc=0"
    exit 0
  fi
  if { [ "${completion_rc}" -ne 0 ] && [ "${completion_rc}" -ne 3 ]; } || \
     { [ "${best_hf_rc}" -ne 0 ] && [ "${best_hf_rc}" -ne 3 ]; }; then
    echo "FATAL: remote completion preflight failed completion_rc=${completion_rc} best_hf_rc=${best_hf_rc} s3=${FULL_CHECKPOINT_S3_URI}" >&2
    preflight_rc="${completion_rc}"
    if [ "${preflight_rc}" -eq 0 ]; then
      preflight_rc="${best_hf_rc}"
    fi
    exit "${preflight_rc}"
  fi
fi

# Pin model weights when the matrix launcher supplies a revision, then train and
# serve from the resolved local snapshot so a moving Hub branch cannot change a
# run.  Continuations may keep GEMMA4_MODEL set to the architecture-bearing base
# model while initializing from a pinned HF export subfolder.
export GEMMA4_INIT_MODEL_REPO="${GEMMA4_INIT_MODEL_REPO:-${GEMMA4_MODEL}}"
export GEMMA4_INIT_MODEL_REVISION="${GEMMA4_INIT_MODEL_REVISION:-${GEMMA4_MODEL_REVISION:-}}"
export GEMMA4_INIT_MODEL_SUBFOLDER="${GEMMA4_INIT_MODEL_SUBFOLDER:-}"
if [ -n "${GEMMA4_INIT_MODEL_S3_URI:-}" ] && [ -z "${GEMMA4_INIT_MODEL_PATH:-}" ]; then
  # Initialize from an HF export on S3 (e.g. another run's global_step_N/actor/huggingface/). Downloaded once per pod; for
  # Gemma 4 the base model's processor_config.json is added when the export lacks it (unified Gemma 4 load; Qwen3 has none).
  GEMMA4_INIT_MODEL_PATH="/tmp/gemma4_init_model/s3_$(echo "${GEMMA4_INIT_MODEL_S3_URI}" | md5sum | cut -c1-12)"
  NEEDS_PROCESSOR_CONFIG="$([[ "${MODEL_TAG}" == qwen3-* ]] && echo 0 || echo 1)" \
  "${VENV}/bin/python" - "${GEMMA4_INIT_MODEL_S3_URI}" "${GEMMA4_INIT_MODEL_PATH}" "${GEMMA4_MODEL}" "${GEMMA4_MODEL_REVISION:-}" <<'PY'
import os, sys
from pathlib import Path
import boto3
from huggingface_hub import hf_hub_download
uri, out, base, rev = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4] or None
bucket, prefix = uri[5:].split("/", 1); prefix = prefix.rstrip("/") + "/"
s3 = boto3.client("s3"); out.mkdir(parents=True, exist_ok=True); n = 0
for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
    for obj in page.get("Contents", []):
        rel = obj["Key"][len(prefix):]
        if not rel or rel.endswith("/"): continue
        dst = out / rel; dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.stat().st_size == obj["Size"]: continue
        s3.download_file(bucket, obj["Key"], str(dst)); n += 1
if os.environ["NEEDS_PROCESSOR_CONFIG"] == "1" and not (out / "processor_config.json").exists():
    src = hf_hub_download(base, "processor_config.json", revision=rev); (out / "processor_config.json").write_bytes(Path(src).read_bytes())
assert (out / "config.json").is_file() and any(out.glob("*.safetensors")), f"incomplete init export at {out}"
print(f"INIT_MODEL_S3 downloaded={n} files -> {out}")
PY
  export GEMMA4_INIT_MODEL_PATH
fi
if [ -n "${GEMMA4_INIT_MODEL_PATH:-}" ]; then
  # Initialize from a LOCAL HF export directory (e.g. an S3-restored actor/huggingface/ of another run). It must already
  # carry the base model's processor_config.json for Gemma 4 (unified Gemma 4 load; see the Hub branch below).
  test -s "${GEMMA4_INIT_MODEL_PATH}/config.json" && { [[ "${MODEL_TAG}" == qwen3-* ]] || test -s "${GEMMA4_INIT_MODEL_PATH}/processor_config.json"; } \
    && ls "${GEMMA4_INIT_MODEL_PATH}"/*.safetensors >/dev/null || { echo "FATAL: GEMMA4_INIT_MODEL_PATH=${GEMMA4_INIT_MODEL_PATH} lacks config.json / processor_config.json / *.safetensors" >&2; exit 2; }
  echo "INIT_MODEL local_path=${GEMMA4_INIT_MODEL_PATH} files=$(ls "${GEMMA4_INIT_MODEL_PATH}" | tr '\n' ' ')"
  MODEL_LOCAL_PATH="${GEMMA4_INIT_MODEL_PATH}"
elif [ -n "${GEMMA4_INIT_MODEL_SUBFOLDER}" ] && [ "${GEMMA4_INIT_MODEL_REPO}" != "${GEMMA4_MODEL}" ]; then
  # Initialize from a pushed HF export (e.g. a distilled student's step_NNNNNN/). Those exports hold only
  # config/weights/tokenizer; the Gemma 4 unified (VLM-class) rollout also needs the base model's processor
  # config, so materialize the subfolder the way the eval pipeline does: download + patch the missing metadata
  # files from GEMMA4_MODEL@GEMMA4_MODEL_REVISION (never load the export as a bare causal LM).
  INIT_EXPORT_DIR="/tmp/gemma4_init_model/$(echo "${GEMMA4_INIT_MODEL_REPO}" | tr '/' '_')__${GEMMA4_INIT_MODEL_SUBFOLDER}"
  "${VENV}/bin/python" rl-distill-scripts/data/download_hf_subfolder.py \
    --repo-id "${GEMMA4_INIT_MODEL_REPO}" ${GEMMA4_INIT_MODEL_REVISION:+--revision "${GEMMA4_INIT_MODEL_REVISION}"} \
    --subfolder "${GEMMA4_INIT_MODEL_SUBFOLDER}" --output-dir "${INIT_EXPORT_DIR}" --overwrite \
    --metadata-repo "${GEMMA4_MODEL}" ${GEMMA4_MODEL_REVISION:+--metadata-revision "${GEMMA4_MODEL_REVISION}"}
  test -s "${INIT_EXPORT_DIR}/config.json" && ls "${INIT_EXPORT_DIR}"/*.safetensors >/dev/null
  echo "INIT_MODEL export=${GEMMA4_INIT_MODEL_REPO}@${GEMMA4_INIT_MODEL_REVISION:-main}/${GEMMA4_INIT_MODEL_SUBFOLDER} -> ${INIT_EXPORT_DIR} files=$(ls "${INIT_EXPORT_DIR}" | tr '\n' ' ')"
  MODEL_LOCAL_PATH="${INIT_EXPORT_DIR}"
else
MODEL_LOCAL_PATH="$(${VENV}/bin/python - <<'PY'
import os
from pathlib import Path

from huggingface_hub import snapshot_download

repo_id = os.environ["GEMMA4_INIT_MODEL_REPO"]
revision = os.environ.get("GEMMA4_INIT_MODEL_REVISION", "")
subfolder = os.environ.get("GEMMA4_INIT_MODEL_SUBFOLDER", "").strip("/")
kwargs = {"repo_id": repo_id}
if revision:
    kwargs["revision"] = revision
if subfolder:
    kwargs["allow_patterns"] = [f"{subfolder}/*"]

snapshot_root = Path(snapshot_download(**kwargs))
model_path = snapshot_root / subfolder if subfolder else snapshot_root
if not (model_path / "config.json").is_file():
    raise FileNotFoundError(f"missing config.json in resolved model path: {model_path}")
if not any(model_path.glob("*.safetensors")):
    raise FileNotFoundError(f"missing safetensors weights in resolved model path: {model_path}")
print(model_path)
PY
)"
fi

# ---------------------------------------------------------------------------------------------------
# Optional on-policy distillation (ONPOLICY_DISTILL_ENABLE=True). A colocated vLLM teacher scores every
# student-sampled response (teacher top-k logprobs via prompt_logprobs) and the actor minimises verl's
# top-k distillation loss (default reverse_kl_topk: sum over the teacher's top-k of q_s (log q_s - log p_t))
# as a supervised loss instead of the DAPO policy loss (use_task_rewards=False zeroes the PG term; the math
# reward is still computed for the train/val accuracy metrics). Same trainer, rollout, validation, checkpoint
# and HF-push paths as RL. Pair with N_RESP_PER_PROMPT=1 and TRAIN_PROMPT_BSZ=TRAIN_PROMPT_MINI_BSZ for a pure
# on-policy update. The current recipe (PG-k1: LOSS_MODE=k1 + USE_POLICY_GRADIENT=True) is set by
# scale_train/launch_qwen3_onpolicy_distill.sh; see docs/RECIPES.md §3.
ONPOLICY_DISTILL_ENABLE="${ONPOLICY_DISTILL_ENABLE:-False}"
# ROLLOUT_CORR_BYPASS=True (INTELLECT-3 / single-rollout-async style IcePop RL, no old-policy pass): the driver
# reuses vLLM's rollout_log_probs as old_log_probs and skips the old log-prob forward pass; each actor worker's loss is
# verl's bypass_mode with ROLLOUT_CORR_LOSS_TYPE (reinforce: -sg(w)*A*log pi, w = pi_train/pi_vLLM from the training
# forward pass, zeroed outside ROLLOUT_IS_THRESHOLD "lower_upper"; no PPO clip). Workers hold their own config copy,
# so the actor's policy_loss must be set here, not by the driver. Defaults keep the decoupled PPO + token-TIS contract.
BYPASS_POLICY_LOSS_OVERRIDES=()
if [ "${ROLLOUT_CORR_BYPASS:-False}" = True ]; then
  BYPASS_POLICY_LOSS_OVERRIDES=(
    actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=True
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type="${ROLLOUT_CORR_LOSS_TYPE:-reinforce}"
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is=token
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold="${ROLLOUT_IS_THRESHOLD:-0.5_5.0}"
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_batch_normalize=False
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs="${ROLLOUT_RS:-null}"
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs_threshold="${ROLLOUT_RS_THRESHOLD:-null}"
  )
fi
DISTILL_OVERRIDES=()
case "${ONPOLICY_DISTILL_ENABLE,,}" in
  1|true|yes|on)
    # Teacher source: ONPOLICY_DISTILL_TEACHER_S3_URI (an HF export on S3, e.g. an RL run's best_hf/) or a pinned Hub repo.
    [ -n "${ONPOLICY_DISTILL_TEACHER_S3_URI:-}" ] || : "${ONPOLICY_DISTILL_TEACHER_REPO:?ONPOLICY_DISTILL_TEACHER_REPO or ONPOLICY_DISTILL_TEACHER_S3_URI is required when ONPOLICY_DISTILL_ENABLE=True}"
    export ONPOLICY_DISTILL_TEACHER_REPO="${ONPOLICY_DISTILL_TEACHER_REPO:-}" ONPOLICY_DISTILL_TEACHER_S3_URI="${ONPOLICY_DISTILL_TEACHER_S3_URI:-}"
    export ONPOLICY_DISTILL_TEACHER_REVISION="${ONPOLICY_DISTILL_TEACHER_REVISION:-}"
    ONPOLICY_DISTILL_LOSS_MODE="${ONPOLICY_DISTILL_LOSS_MODE:-reverse_kl_topk}"
    ONPOLICY_DISTILL_TOPK="${ONPOLICY_DISTILL_TOPK:-128}"
    ONPOLICY_DISTILL_TEACHER_TP="${ONPOLICY_DISTILL_TEACHER_TP:-2}"
    ONPOLICY_DISTILL_TEACHER_GPU_MEM_UTIL="${ONPOLICY_DISTILL_TEACHER_GPU_MEM_UTIL:-0.20}"
    # Level-1 vLLM sleep parks the teacher's weights + KV in host RAM between scoring calls, so the actor
    # update sees the same free memory as a plain RL run. Set False if cumem sleep misbehaves (then lower
    # ROLLOUT_GPU_MEMORY_UTILIZATION / raise ONPOLICY_DISTILL_TEACHER_TP to make room).
    ONPOLICY_DISTILL_TEACHER_SLEEP="${ONPOLICY_DISTILL_TEACHER_SLEEP:-True}"
    ONPOLICY_DISTILL_USE_TASK_REWARDS="${ONPOLICY_DISTILL_USE_TASK_REWARDS:-False}"
    ONPOLICY_DISTILL_USE_POLICY_GRADIENT="${ONPOLICY_DISTILL_USE_POLICY_GRADIENT:-False}"
    ONPOLICY_DISTILL_LOSS_COEF="${ONPOLICY_DISTILL_LOSS_COEF:-1.0}"
    ONPOLICY_DISTILL_LOSS_MAX_CLAMP="${ONPOLICY_DISTILL_LOSS_MAX_CLAMP:-null}"
    ONPOLICY_DISTILL_LOG_PROB_MIN_CLAMP="${ONPOLICY_DISTILL_LOG_PROB_MIN_CLAMP:-null}"
    if [ "$((n_gpus % ONPOLICY_DISTILL_TEACHER_TP))" -ne 0 ]; then
      echo "FATAL: ONPOLICY_DISTILL_TEACHER_TP=${ONPOLICY_DISTILL_TEACHER_TP} must divide n_gpus=${n_gpus}" >&2
      exit 2
    fi
    # Pin and materialise the teacher. The Gemma 4 teacher must load through the unified (VLM-class) vLLM
    # path, which needs the repo's processor config next to the weights (never a bare causal-LM override);
    # Qwen3 teachers have no processor config.
    TEACHER_LOCAL_PATH="$(NEEDS_PROCESSOR_CONFIG="$([[ "${MODEL_TAG}" == qwen3-* ]] && echo 0 || echo 1)" ${VENV}/bin/python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
if os.environ["ONPOLICY_DISTILL_TEACHER_S3_URI"]:
    import hashlib
    import boto3
    uri = os.environ["ONPOLICY_DISTILL_TEACHER_S3_URI"]
    bucket, prefix = uri[5:].split("/", 1); prefix = prefix.rstrip("/") + "/"
    path = Path("/tmp/onpolicy_teacher") / ("s3_" + hashlib.md5(uri.encode()).hexdigest()[:12])
    s3 = boto3.client("s3"); path.mkdir(parents=True, exist_ok=True)
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(prefix):]
            if not rel or rel.endswith("/"): continue
            dst = path / rel; dst.parent.mkdir(parents=True, exist_ok=True)
            if not (dst.exists() and dst.stat().st_size == obj["Size"]):
                s3.download_file(bucket, obj["Key"], str(dst))
else:
    kwargs = {"repo_id": os.environ["ONPOLICY_DISTILL_TEACHER_REPO"]}
    if os.environ.get("ONPOLICY_DISTILL_TEACHER_REVISION"):
        kwargs["revision"] = os.environ["ONPOLICY_DISTILL_TEACHER_REVISION"]
    path = Path(snapshot_download(**kwargs))
required_files = ("config.json", "processor_config.json", "tokenizer_config.json") if os.environ["NEEDS_PROCESSOR_CONFIG"] == "1" \
    else ("config.json", "tokenizer_config.json")
for required in required_files:
    if not (path / required).is_file():
        raise FileNotFoundError(f"teacher snapshot {path} lacks {required}")
if not any(path.glob("*.safetensors")):
    raise FileNotFoundError(f"teacher snapshot {path} has no safetensors weights")
print(path)
PY
)"
    DISTILL_OVERRIDES=(
      ++distillation.enabled=True
      ++distillation.num_workers=8
      ++distillation.distillation_loss.loss_mode="${ONPOLICY_DISTILL_LOSS_MODE}"
      ++distillation.distillation_loss.topk="${ONPOLICY_DISTILL_TOPK}"
      ++distillation.distillation_loss.use_task_rewards="${ONPOLICY_DISTILL_USE_TASK_REWARDS}"
      ++distillation.distillation_loss.use_policy_gradient="${ONPOLICY_DISTILL_USE_POLICY_GRADIENT}"
      ++distillation.distillation_loss.distillation_loss_coef="${ONPOLICY_DISTILL_LOSS_COEF}"
      ++distillation.distillation_loss.loss_max_clamp="${ONPOLICY_DISTILL_LOSS_MAX_CLAMP}"
      ++distillation.distillation_loss.log_prob_min_clamp="${ONPOLICY_DISTILL_LOG_PROB_MIN_CLAMP}"
      ++distillation.teacher_model.model_path="${TEACHER_LOCAL_PATH}"
      ++distillation.teacher_model.enable_resource_pool=False
      ++distillation.teacher_model.n_gpus_per_node="${n_gpus}"
      ++distillation.teacher_model.nnodes=0
      ++distillation.teacher_model.inference.tensor_model_parallel_size="${ONPOLICY_DISTILL_TEACHER_TP}"
      ++distillation.teacher_model.inference.gpu_memory_utilization="${ONPOLICY_DISTILL_TEACHER_GPU_MEM_UTIL}"
      ++distillation.teacher_model.inference.enforce_eager=True
      ++distillation.teacher_model.inference.prompt_length="${MAX_PROMPT_LENGTH}"
      ++distillation.teacher_model.inference.response_length="${MAX_RESPONSE_LENGTH}"
      ++distillation.teacher_model.inference.max_model_len="$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1))"
      ++distillation.teacher_model.inference.temperature=1.0
      ++distillation.teacher_model.inference.free_cache_engine="${ONPOLICY_DISTILL_TEACHER_SLEEP}"
      ++distillation.teacher_model.inference.enable_sleep_mode="${ONPOLICY_DISTILL_TEACHER_SLEEP}"
      ++distillation.teacher_model.inference.engine_kwargs.vllm.max_logprobs="${ONPOLICY_DISTILL_TOPK}"
    )
    echo "ONPOLICY_DISTILL teacher=${ONPOLICY_DISTILL_TEACHER_S3_URI:-${ONPOLICY_DISTILL_TEACHER_REPO}@${ONPOLICY_DISTILL_TEACHER_REVISION:-main}} path=${TEACHER_LOCAL_PATH} loss=${ONPOLICY_DISTILL_LOSS_MODE} topk=${ONPOLICY_DISTILL_TOPK} teacher_tp=${ONPOLICY_DISTILL_TEACHER_TP} teacher_util=${ONPOLICY_DISTILL_TEACHER_GPU_MEM_UTIL} sleep=${ONPOLICY_DISTILL_TEACHER_SLEEP} task_rewards=${ONPOLICY_DISTILL_USE_TASK_REWARDS} policy_gradient=${ONPOLICY_DISTILL_USE_POLICY_GRADIENT}"
    ;;
esac
if [ "${DIFFICULTY_DATASET_SOURCE}" = qwen3_30b_bands_v2 ]; then
  "${VENV}/bin/python" rl-distill-scripts/data/prepare_deepscaler_qwen3_30b_difficulty_v2_rl_data.py \
    --data-dir "${DATA_DIR}" --band "${DIFFICULTY_DATASET}" --validation-repeats "${VALIDATION_REPEATS:-16}"
  DEFAULT_VAL_FILES="['${DATA_DIR}/${IN_DIST_VAL_BASENAME}']"
elif [ "${DIFFICULTY_DATASET_SOURCE}" = qwen3_30b_bands ]; then
  "${VENV}/bin/python" rl-distill-scripts/data/prepare_deepscaler_qwen3_30b_difficulty_rl_data.py \
    --data-dir "${DATA_DIR}" --band "${DIFFICULTY_DATASET}" --validation-repeats 16
  DEFAULT_VAL_FILES="['${DATA_DIR}/${IN_DIST_VAL_BASENAME}']"
elif [ "${DIFFICULTY_DATASET_SOURCE}" = gemma4_26b_bands ]; then
  "${VENV}/bin/python" rl-distill-scripts/data/prepare_deepscaler_gemma4_26b_difficulty_rl_data.py \
    --data-dir "${DATA_DIR}" --band "${DIFFICULTY_DATASET}" --validation-repeats 16
  DEFAULT_VAL_FILES="['${DATA_DIR}/${IN_DIST_VAL_BASENAME}']"
elif [ "${DIFFICULTY_DATASET}" = strict4of4 ]; then
  DATA_DIR="${DATA_DIR}" bash rl-distill-scripts/data/prepare_deepscaler_4of4strict_rl_data.sh
  DEFAULT_VAL_FILES="['${DATA_DIR}/${IN_DIST_VAL_BASENAME}']"
else
  "${VENV}/bin/python" rl-distill-scripts/data/prepare_deepscaler_easy_medium_rl_data.py \
    --data-dir "${DATA_DIR}" --min-validation-rows "${MIN_VALIDATION_ROWS:-8000}"
  DEFAULT_VAL_FILES="['${DATA_DIR}/${IN_DIST_VAL_BASENAME}','${DATA_DIR}/math__gsm8k_test_x7.parquet','${DATA_DIR}/math__math_500_x16.parquet']"
fi

TRAIN_FILE="${TRAIN_FILE:-${DATA_DIR}/${TRAIN_BASENAME}}"
VAL_FILES="${VAL_FILES:-${DEFAULT_VAL_FILES}}"

# ScaleTrain's /tmp is an emptyDir and disappears with a preempted pod.  When a
# remote prefix is configured, recover the newest checkpoint whose completion
# manifest was uploaded last.  That checkpoint includes Adam, scheduler/RNG
# extras, and the StatefulDataLoader cursor; the ordinary HF export does not.
if [ -n "${FULL_CHECKPOINT_S3_URI:-}" ]; then
  "${VENV}/bin/python" rl-distill-scripts/full_checkpoint_s3.py restore-latest \
    --checkpoint-root "${CKPTS_DIR}" \
    --s3-uri "${FULL_CHECKPOINT_S3_URI}"
  if [ -f "${CKPTS_DIR}/latest_checkpointed_iteration.txt" ]; then
    export RESUME_MODE=auto
    export DATALOADER_SKIP_BATCHES=0
  fi
fi

# TORCH_CUDNN_SDPA_ENABLED=0 disables PyTorch's cuDNN fused-attention SDPA backend in the workers (falls back to flash/efficient/math).
# The E4B fast-layout runs hit `RuntimeError: Expected mha_graph.execute(...).is_good()` inside update_actor (2026-09-17 02:51Z,
# seed 44 step 79) -- a cuDNN graph failure on some padded micro-batch shape, deterministic on that batch. Default 1 = unchanged.
# RUN_RAY_ADDRESS (optional): connect to a head node the caller started with fixed agent ports instead of ray.init(address=local).
# Needed on the overloaded shared devbox: with unassigned ports the raylet waits only 15 s (hardcoded, Ray 2.58
# port_persistence.h) for the Python dashboard/runtime-env agents to publish their port files and aborts otherwise.
status=0
MODEL_TAG="${MODEL_TAG}" MODEL_REPO="${GEMMA4_MODEL}" MODEL_PATH="${MODEL_LOCAL_PATH}" \
WRAP_LAYER_CLS="${WRAP_LAYER_CLS}" \
HF_PUSH_REPO="${HF_PUSH_REPO:-${DEFAULT_HF_PUSH_REPO}}" \
EXP_NAME="${EXP_NAME:-${DEFAULT_EXP_NAME}}" \
DATA_SEED="${SEED}" \
TRAIN_FILE="${TRAIN_FILE}" \
VAL_FILES="${VAL_FILES}" \
GEMMA3_CHAT_TEMPLATE_FILE="${GEMMA3_CHAT_TEMPLATE_FILE:-${CHAT_TEMPLATE_DEFAULT}}" \
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH}" MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH}" OVERLONG_BUFFER_LEN="${OVERLONG_BUFFER_LEN:-4096}" \
LOG_VAL_GENERATIONS="${LOG_VAL_GENERATIONS:-100}" LOG_TRAIN_GENERATIONS="${LOG_TRAIN_GENERATIONS:-100}" \
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.65}" \
N_GPUS_PER_NODE="${n_gpus}" NNODES=1 OFFLOAD="${OFFLOAD:-False}" SAVE_FREQ="${SAVE_FREQ:-25}" \
RAY_ADDRESS="${RUN_RAY_ADDRESS:-local}" VERL_VLLM_PORT_BASE="${VERL_VLLM_PORT_BASE:-52000}" \
DATA_DIR="${DATA_DIR}" CKPTS_DIR="${CKPTS_DIR}" \
    bash rl-distill-scripts/run_dapo_rl.sh \
      +ray_kwargs.ray_init._temp_dir="${RAY_TEMP_DIR}" \
      +ray_kwargs.ray_init.include_dashboard=False \
      +ray_kwargs.ray_init.runtime_env.env_vars.HF_HOME="${HF_HOME}" \
      +ray_kwargs.ray_init.runtime_env.env_vars.CUDA_HOME="${CUDA_HOME:-}" \
      +ray_kwargs.ray_init.runtime_env.env_vars.PATH="${PATH}" \
      +ray_kwargs.ray_init.runtime_env.env_vars.LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" \
      +ray_kwargs.ray_init.runtime_env.env_vars.PYTORCH_CUDA_ALLOC_CONF="'${PYTORCH_CUDA_ALLOC_CONF:-}'" \
      +ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ATTENTION_BACKEND="TRITON_ATTN" \
      +ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_FLASHINFER_SAMPLER="'0'" \
      +ray_kwargs.ray_init.runtime_env.env_vars.VERL_FSDP2_LOCAL_LOAD="'${VERL_FSDP2_LOCAL_LOAD:-${FSDP2_LOCAL_LOAD_DEFAULT}}'" \
      +ray_kwargs.ray_init.runtime_env.env_vars.VERL_FSDP2_WRAP_EMBED_LM_HEAD="'${VERL_FSDP2_WRAP_EMBED_LM_HEAD:-1}'" \
      +ray_kwargs.ray_init.runtime_env.env_vars.TORCH_CUDNN_SDPA_ENABLED="'${TORCH_CUDNN_SDPA_ENABLED:-1}'" \
      `# VERL_GEMMA4_CUDNN_SDPA / VERL_GEMMA4_EVAL_CUDNN_SDPA: the FSDP engine (_set_gemma4_cudnn_sdpa) forces cuDNN SDPA ON for every` \
      `# Gemma 4 train forward unless VERL_GEMMA4_CUDNN_SDPA=0 -- TORCH_CUDNN_SDPA_ENABLED alone never reaches update_actor.` \
      +ray_kwargs.ray_init.runtime_env.env_vars.VERL_GEMMA4_CUDNN_SDPA="'${VERL_GEMMA4_CUDNN_SDPA:-1}'" \
      +ray_kwargs.ray_init.runtime_env.env_vars.VERL_GEMMA4_EVAL_CUDNN_SDPA="'${VERL_GEMMA4_EVAL_CUDNN_SDPA:-${VERL_GEMMA4_CUDNN_SDPA:-1}}'" \
      +ray_kwargs.ray_init.runtime_env.env_vars.VERL_SKIP_VLLM_MM_WEIGHT_RELOAD="'${VERL_SKIP_VLLM_MM_WEIGHT_RELOAD}'" \
      "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_ROLLOUT_EXTRA_STOP='${VERL_ROLLOUT_EXTRA_STOP}'" \
      "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_ROLLOUT_EXTRA_STOP_TOKEN_IDS='${VERL_ROLLOUT_EXTRA_STOP_TOKEN_IDS}'" \
      actor_rollout_ref.model.use_remove_padding=False \
      +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
      ++actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes="${UPDATE_WEIGHTS_BUCKET_MB:-8192}" \
      actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}" \
      ++actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes="${VLLM_KV_CACHE_MEMORY_BYTES}" \
      actor_rollout_ref.rollout.enforce_eager="${ROLLOUT_ENFORCE_EAGER}" \
      `# NOTE: the new engine path reads these from actor.fsdp_config (ActorConfig.__post_init__ sets` \
      `# engine = fsdp_config); the bare actor.* twins are legacy dp_actor fields — set BOTH.` \
      ++actor_rollout_ref.actor.fsdp_config.entropy_from_logits_with_chunking=True \
      ++actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True \
      ++actor_rollout_ref.actor.fsdp_config.offload_policy="${FSDP_CPU_OFFLOAD_POLICY}" \
      ++actor_rollout_ref.actor.fsdp_config.max_padded_tokens_per_microbatch="${MAX_PADDED_TOKENS_PER_MICROBATCH}" \
      ++actor_rollout_ref.actor.fsdp_config.infer_max_padded_tokens_per_microbatch="${INFER_MAX_PADDED_TOKENS_PER_MICROBATCH}" \
      ++actor_rollout_ref.ref.fsdp_config.infer_max_padded_tokens_per_microbatch="${INFER_MAX_PADDED_TOKENS_PER_MICROBATCH}" \
      actor_rollout_ref.actor.router_replay.mode="${ROUTER_REPLAY_MODE}" \
      actor_rollout_ref.actor.fsdp_config.router_replay.mode="${ROUTER_REPLAY_MODE}" \
      actor_rollout_ref.rollout.enable_rollout_routing_replay="${ENABLE_ROLLOUT_ROUTING_REPLAY}" \
      ++actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
      `# gemma-4 has no flash-attn CE fast path; naive entropy does a monolithic logits.float() over` \
      `# 24576 tokens x 262k vocab (~26GB) -> OOM at train step 1. Chunked entropy + checkpointing fix it.` \
      ++actor_rollout_ref.actor.entropy_checkpointing=True \
      `# padded-forward logits are bsz x padded_len x 262k-vocab; dynamic packing by REAL tokens lets` \
      `# padding inflate that to ~26GB bf16 (OOM). Without rmpad (unsafe for gemma-4: no varlen attn,` \
      `# no monkey patch), cap the forward at ONE sequence: logits <= ~13GB, predictable memory.` \
      actor_rollout_ref.actor.use_dynamic_bsz=False \
      actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False \
      actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
      actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BATCH_SIZE_PER_GPU}" \
      actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${INFER_MICRO_BATCH_SIZE_PER_GPU}" \
      actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${INFER_MICRO_BATCH_SIZE_PER_GPU}" \
      `# vLLM sleep mode. VLLM_SLEEP_MODE=False (default): engine stays resident and weight-sync loads into` \
      `# the live engine -- chosen when cumem sleep/wake was fragile (wake_up OOM once Adam states lived on` \
      `# GPU; cumem invalid-argument on E4B). VLLM_SLEEP_MODE=True: level-1 sleep parks the bf16 weights in` \
      `# host RAM during the update, freeing ~52 GB/GPU for 26B-A4B; with OFFLOAD=True and no FSDP CPU` \
      `# offload policy that cut update_actor from 1625 s to 110 s (8xH100, 2026-09-03, see` \
      `# docs/GEMMA4_RESULTS.md).` \
      actor_rollout_ref.rollout.free_cache_engine="${VLLM_SLEEP_MODE}" \
      ++actor_rollout_ref.rollout.enable_sleep_mode="${VLLM_SLEEP_MODE}" \
      ++trainer.early_stopping.enabled="${EARLY_STOPPING_ENABLED:-False}" \
      ++trainer.early_stopping.metric="${EARLY_STOPPING_METRIC:-val-core/math/acc/mean@16}" \
      ++trainer.early_stopping.mode="${EARLY_STOPPING_MODE:-max}" \
      ++trainer.early_stopping.patience="${EARLY_STOPPING_PATIENCE:-5}" \
      ++trainer.early_stopping.min_delta="${EARLY_STOPPING_MIN_DELTA:-0.0}" \
      ++trainer.early_stopping.miss_tolerance="${EARLY_STOPPING_MISS_TOLERANCE:-0.0}" \
      ++trainer.early_stopping.include_initial_validation="${EARLY_STOPPING_INCLUDE_INITIAL_VALIDATION:-True}" \
      ++trainer.early_stopping.equal_resets_patience="${EARLY_STOPPING_EQUAL_RESETS_PATIENCE:-False}" \
      `# Forward ordinary experiment overrides first. The rollout-correction settings below are` \
      `# deliberately last so every Gemma 4 run uses the same always-on token TIS contract.` \
      "${DISTILL_OVERRIDES[@]}" \
      "$@" \
      actor_rollout_ref.rollout.calculate_log_probs=True \
      algorithm.rollout_correction.rollout_is=token \
      `# ROLLOUT_IS_THRESHOLD: 2.0 = token TIS (clamp max 2); "0.5_2.0" = IcePop token mask (weights zeroed outside [0.5, 2])` \
      algorithm.rollout_correction.rollout_is_threshold="${ROLLOUT_IS_THRESHOLD:-2.0}" \
      algorithm.rollout_correction.rollout_is_batch_normalize=False \
      algorithm.rollout_correction.rollout_rs="${ROLLOUT_RS:-null}" \
      algorithm.rollout_correction.rollout_rs_threshold="${ROLLOUT_RS_THRESHOLD:-null}" \
      algorithm.rollout_correction.bypass_mode="${ROLLOUT_CORR_BYPASS:-False}" \
      ++algorithm.rollout_correction.loss_type="${ROLLOUT_CORR_LOSS_TYPE:-ppo_clip}" \
      "${BYPASS_POLICY_LOSS_OVERRIDES[@]}" || status=$?
# Compiled rollout mode requires a writable, reusable cache per child. The
# matrix wrappers isolate VLLM/TRITON/TorchInductor cache roots so concurrent
# packed E2B children cannot corrupt one another's artifacts.
# Forensics on failure: the silent native worker deaths never reach the pod stdout — dump the Ray
# worker stderr files + kernel OOM evidence so the next failure is diagnosable from Datadog/kubectl.
if [ "${status}" -ne 0 ]; then
  echo "===== FORENSICS: ray worker stderr tails ====="
  for f in "${RAY_TEMP_DIR}"/session_*/logs/worker-*.err; do
    [ -s "$f" ] || continue
    if grep -qiE "error|fatal|abort|segfault|SIG|out of memory|Traceback" "$f"; then
      echo "--- $f ---"; tail -40 "$f"
    fi
  done
  echo "===== FORENSICS: raylet + dmesg ====="
  tail -30 "${RAY_TEMP_DIR}"/session_*/logs/raylet.err 2>/dev/null || true
  dmesg 2>/dev/null | tail -30 || true
fi

if [ "${status}" -eq 0 ] && [ -n "${FULL_CHECKPOINT_S3_URI:-}" ]; then
  FINAL_CHECKPOINT_STEP="$("${VENV}/bin/python" -c \
    'import json, sys; print(int(json.load(open(sys.argv[1]))["final_step"]))' \
    "${CKPTS_DIR}/run_outcome.json")" || status=$?
fi
if [ "${status}" -eq 0 ] && [ -n "${RUN_ARTIFACT_S3_URI:-}" ]; then
  "${VENV}/bin/python" rl-distill-scripts/full_checkpoint_s3.py publish-best-hf \
    --checkpoint-root "${CKPTS_DIR}" \
    --s3-uri "${RUN_ARTIFACT_S3_URI}" || status=$?
fi
if [ "${status}" -eq 0 ] && [ -n "${FULL_CHECKPOINT_S3_URI:-}" ]; then
  "${VENV}/bin/python" rl-distill-scripts/full_checkpoint_s3.py complete-run \
    --s3-uri "${FULL_CHECKPOINT_S3_URI}" \
    --expected-step "${FINAL_CHECKPOINT_STEP}" \
    --expected-world-size "${n_gpus}" \
    --model "${GEMMA4_MODEL}" \
    --difficulty "${DIFFICULTY_DATASET}" \
    --seed "${SEED}" \
    --wandb-run-id "${WANDB_RUN_ID}" \
    --hf-repo "${HF_PUSH_REPO:-${DEFAULT_HF_PUSH_REPO}}" \
    --receipt-path "${CKPTS_DIR}/run_complete.json" || status=$?
fi
# The wandb uploader can die mid-run ("Fatal error while uploading data") while metrics keep
# writing to the local .wandb transaction log; a final `wandb sync` backfills the server copy.
# (Observed 2026-07-27 on the E4B 8k run — pod-log parsing recovered it, but this is cheaper.)
echo "===== final wandb sync (backfill any uploader failures) ====="
# W&B 0.31 removed --sync-all. Explicit transaction files also avoid scanning
# a different ./wandb directory or uploading another run from a shared root.
WANDB_BACKFILL_RUN_LOGS=()
if [ -n "${WANDB_RUN_ID:-}" ] && [ -d "${WANDB_DIR}" ]; then
  while IFS= read -r -d '' wandb_run_log; do
    WANDB_BACKFILL_RUN_LOGS+=("${wandb_run_log}")
  done < <(find "${WANDB_DIR}" -type f -name "run-${WANDB_RUN_ID}.wandb" -print0)
fi
if [ "${#WANDB_BACKFILL_RUN_LOGS[@]}" -gt 0 ]; then
  "${VENV}/bin/wandb" sync --yes --include-online --include-synced \
    "${WANDB_BACKFILL_RUN_LOGS[@]}" 2>&1 | tail -5 || true
else
  echo "WANDB_BACKFILL_SKIPPED no transaction logs for the configured run"
fi

echo "RUN_DONE rc=${status}"
exit "${status}"
