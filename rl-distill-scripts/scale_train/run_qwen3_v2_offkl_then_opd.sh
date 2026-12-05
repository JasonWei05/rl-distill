#!/usr/bin/env bash
# ScaleTrain pod entry (2 GPUs): off-policy top-k KL warm start, then the standard OPD recipe, in ONE job.
#   stage 1  teacher traces: TRACE_SPEC (run_gemma4_bestckpt_trace_collection.sh) = 3000 v2 train questions x 1 sample + 300 val x 1,
#            top-128 logprobs, temp 1, 8192 tokens; skipped once the S3 bundle has COMPLETE.json
#   stage 2  off-policy top-128 forward-KL distillation WITH the tail bucket into the student base (run_gemma4_distill_one.sh):
#            batch OFFKL_BATCH, LR OFFKL_LR, OFFKL_WARMUP warmup steps then constant (as OPD), OFFKL_STEPS steps, HF export of the
#            final step on S3; skipped once that step is on S3
#   stage 3  OPD with the exact env of a previous OPD run (OFFKL_OPD_SPEC json in the code archive), the student initialized
#            from the stage-2 export (GEMMA4_INIT_MODEL_S3_URI); resumes from its own S3 full checkpoints after preemption
# Required env: OFFKL_OPD_SPEC (path, relative to the repo root, of the OPD env json), TRACE_SPEC, STUDENT (q1p7b), OFFKL_S3.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "${PROJECT_ROOT}"
export PATH="${PROJECT_ROOT}/.venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
echo "OFFKL_OPD_START $(date -u +%FT%TZ) host=$(hostname)"
: "${OFFKL_OPD_SPEC:?}" "${TRACE_SPEC:?}" "${STUDENT:?}" "${OFFKL_S3:?}"
test -s "${OFFKL_OPD_SPEC}" || { echo "FATAL: missing ${OFFKL_OPD_SPEC}" >&2; exit 2; }
if [ -f .env ]; then set -a; source .env; set +a; fi
: "${HF_TOKEN:?HF_TOKEN missing}" "${WANDB_API_KEY:?WANDB_API_KEY missing}"
export PATH="${HOME}/.local/bin:/root/.local/bin:${PATH}"
command -v uv >/dev/null 2>&1 || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="${HOME}/.local/bin:${PATH}"; }
export VENV="${VENV:-/tmp/.venv-gemma4}" GEMMA4_CUDA_VARIANT="${GEMMA4_CUDA_VARIANT:-cu129}"
[ -x "${VENV}/bin/python" ] || VENV="${VENV}" bash rl-distill-scripts/setup_env_gemma4.sh
export PATH="${VENV}/bin:${PATH}"
command -v aws >/dev/null || { echo "FATAL: aws CLI missing" >&2; exit 2; }
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${NETWORK_INTERFACE_NAME:-eth0}}" NCCL_SOCKET_FAMILY="${NCCL_SOCKET_FAMILY:-AF_INET6}" GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${NETWORK_INTERFACE_NAME:-eth0}}"
n_gpus="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"; (( n_gpus >= 2 )) || { echo "FATAL: needs 2 GPUs, got ${n_gpus}" >&2; exit 2; }
GPU_IDS_CSV="$(seq -s, 0 $((n_gpus - 1)))"; unset CUDA_VISIBLE_DEVICES
OFFKL_STEPS="${OFFKL_STEPS:-50}"
DISTILL_S3="${OFFKL_S3}/distill-ckpts"

# --- stage 1: traces (subshell: its exports must not leak into the later stages) ---------------------------------------------
TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-4b-rl-traces-topk128-v2data}"
if aws s3 ls "${TRACE_S3_BASE}/${TRACE_SPEC}/COMPLETE.json" >/dev/null 2>&1; then
  echo "OFFKL stage1: ${TRACE_S3_BASE}/${TRACE_SPEC} complete -> skipping"
else
  echo "OFFKL stage1: traces start $(date -u +%FT%TZ)"
  ( TRACE_SPEC="${TRACE_SPEC}" TEACHER_SOURCE=s3 TRACE_GPU_IDS="${GPU_IDS_CSV}" TENSOR_PARALLEL_SIZE=1 TRACE_S3_BASE="${TRACE_S3_BASE}" \
      PROMPTS_PER_SHARD=32 MAX_NUM_SEQS=256 TRAIN_SAMPLES_PER_QUESTION="${TRACE_SAMPLES_PER_QUESTION:-1}" VALIDATION_SAMPLES_PER_QUESTION=1 \
      TRACE_S3_MIRROR_ENABLE=true bash rl-distill-scripts/scale_train/run_gemma4_bestckpt_trace_collection.sh )
  echo "OFFKL stage1: done $(date -u +%FT%TZ)"
fi

# --- stage 2: off-policy top-k forward KL with the tail bucket -------------------------------------------------------------------
if aws s3 ls "${DISTILL_S3}/global_step_${OFFKL_STEPS}/_REMOTE_COMPLETE.json" >/dev/null 2>&1; then
  echo "OFFKL stage2: step ${OFFKL_STEPS} on S3 -> skipping"
else
  echo "OFFKL stage2: distill start $(date -u +%FT%TZ) s3=${DISTILL_S3}"
  (
    export TRAIN_BATCH_SIZE="${OFFKL_BATCH:-64}" LR="${OFFKL_LR:-2e-6}" TOTAL_TRAINING_STEPS="${OFFKL_STEPS}" TOTAL_EPOCHS=100
    export LR_WARMUP_STEPS="${OFFKL_WARMUP:-20}" LR_SCHEDULER_TYPE=constant MIN_LR_RATIO=1.0 TEST_FREQ=10 SAVE_FREQ="${OFFKL_STEPS}"
    export TRAIN_SAMPLES_PER_QUESTION="${TRACE_SAMPLES_PER_QUESTION:-1}" SOURCE_QUESTIONS=3000 TRAIN_QUESTIONS=3000 VALIDATION_QUESTIONS=128
    export MICRO_BATCH_SIZE_PER_GPU=4 MAX_PADDED_TOKENS_PER_MICROBATCH=8192 FULL_VOCAB_KL_CHUNK_SIZE=4096 VERL_FAIL_ON_NONFINITE_GRAD=0
    export TOPK_KL_TAIL_BUCKET=true
    export CHECKPOINT_SAVE_CONTENTS='["model","optimizer","extra","hf_model"]' MAX_CKPT_TO_KEEP=1
    export REMOTE_CHECKPOINT_ENABLE=true ROLLING_CHECKPOINT_FREQ=0 ROLLING_HF_EXPORT=true ROLLING_HF_EXPORT_S3=true REMOTE_CHECKPOINT_S3_URI="${DISTILL_S3}"
    export HF_PUSH_ENABLE=false HF_PUSH_DELETE_LOCAL=false FSDP_OFFLOAD=false ALLOW_UNDERSIZED_STUDENT_LAYOUT=true
    export PROJECT_NAME="${OFFKL_WANDB_PROJECT:-DAPO}" WANDB_ENTITY="${WANDB_ENTITY:-rl-distill}"
    export EXP_NAME="${OFFKL_EXP_NAME:-${TRACE_SPEC}-to-${STUDENT}-offkl-tail-bs${TRAIN_BATCH_SIZE}-s${OFFKL_STEPS}-lr${LR}}"
    free_gb="$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)"
    (( free_gb >= 100 )) || { echo "FATAL: /tmp has ${free_gb} GB free" >&2; exit 2; }
    TEACHER_SPEC="${TRACE_SPEC}" STUDENT="${STUDENT}" DISTILL_GPU_IDS="${GPU_IDS_CSV}" TRACE_S3_BASE="${TRACE_S3_BASE}" \
      bash rl-distill-scripts/scale_train/run_gemma4_distill_one.sh
  )
  aws s3 ls "${DISTILL_S3}/global_step_${OFFKL_STEPS}/huggingface/config.json" >/dev/null || { echo "FATAL: no HF export at ${DISTILL_S3}/global_step_${OFFKL_STEPS}" >&2; exit 2; }
  echo "OFFKL stage2: done $(date -u +%FT%TZ)"
fi

# --- stage 3: OPD with a previous run's exact env, student = the stage-2 export ------------------------------------------------
mapfile -t OPD_ENV < <("${VENV}/bin/python" - "${OFFKL_OPD_SPEC}" <<'PY'
import json, sys
for k, v in json.load(open(sys.argv[1]))["env"].items():
    print(f"{k}={v}")
PY
)
echo "OFFKL stage3: OPD start $(date -u +%FT%TZ) init=${DISTILL_S3}/global_step_${OFFKL_STEPS}/huggingface (${#OPD_ENV[@]} env vars from ${OFFKL_OPD_SPEC})"
exec env "${OPD_ENV[@]}" GEMMA4_INIT_MODEL_S3_URI="${DISTILL_S3}/global_step_${OFFKL_STEPS}/huggingface" \
  bash rl-distill-scripts/scale_train/run_qwen3_v2_optimized_rl.sh
