#!/usr/bin/env bash
# 1.7B base -> fresh 4B base, with revised zero8 very-hard teacher traces.
# All stages resume from durable S3 artifacts. Invoked on four H100s.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
export PATH="${ROOT}/.venv/bin:${HOME}/.local/bin:/root/.local/bin:/usr/local/cuda/bin:${PATH}"
export VENV="${VENV:-/tmp/.venv-gemma4}" GEMMA4_CUDA_VARIANT=cu129
export AWS_DEFAULT_REGION=us-west-2 AWS_REGION=us-west-2
export HF_HOME=/tmp/hf_cache HF_HUB_CACHE=/tmp/hf_cache/hub
export WANDB_ENTITY=rl-distill WANDB_ORG=jwwei-carnegie-mellon-university-org
export NCCL_SOCKET_IFNAME=eth0 NCCL_SOCKET_FAMILY=AF_INET6 GLOO_SOCKET_IFNAME=eth0
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
: "${EXPERIMENT_S3:?missing experiment output prefix}"
: "${EVAL_TASK_MANIFEST_S3_URI:?missing evaluation manifest}"
: "${EVAL_TASK_MANIFEST_SHA256:?missing evaluation manifest hash}"
WORK=/tmp/qwen3-four-band-base-distill
OLD_TRACE_URI=s3://scale-ml/genai/rl-distill/qwen3-4b-base-traces-topk128-v1/q1p7b-base-all
export NEW_TRACE_URI="${EXPERIMENT_S3}/traces/q1p7b-base-veryhard-zero8"
mkdir -p "${WORK}/sources/very_hard" "${WORK}/sources/emh"

echo "FOUR_BAND_STAGE traces $(date -u +%FT%TZ)"
if ! aws s3 ls "${NEW_TRACE_URI}/COMPLETE.json" >/dev/null 2>&1; then
  TRACE_SPEC=q1p7b-base-veryhard-zero8 TEACHER_SOURCE=hf \
    MODEL_DIR=/tmp/gemma4_trace_models/q1p7b-base-all \
    OUTPUT_ROOT="${WORK}/sources/very_hard" TRACE_OUTPUT_S3_URI="${NEW_TRACE_URI}" \
    TRAIN_SAMPLES_PER_QUESTION=8 VALIDATION_SAMPLES_PER_QUESTION=1 \
    TRACE_GPU_IDS=0,1,2,3 TENSOR_PARALLEL_SIZE=1 TRACE_STREAMING=true \
    PROMPTS_PER_SHARD=32 MAX_NUM_SEQS=256 TRACE_FINALIZE_WORKERS=16 \
    bash rl-distill-scripts/scale_train/run_gemma4_bestckpt_trace_collection.sh
fi
if [[ ${RUN_STAGE:-all} == traces ]]; then exit 0; fi
[ -x "${VENV}/bin/python" ] || bash rl-distill-scripts/setup_env_gemma4.sh
source "${VENV}/bin/activate"
export PATH="${VENV}/bin:${PATH}"
export CUDA_HOME="$(readlink -f /usr/local/cuda)"
# Do not redownload the raw streaming records once finalized parquet is durable.
aws s3 sync --only-show-errors "${NEW_TRACE_URI}/" "${WORK}/sources/very_hard/" --exclude '*/raw/*'
aws s3 sync --only-show-errors "${OLD_TRACE_URI}/" "${WORK}/sources/emh/"
python rl-distill-scripts/data/prepare_qwen3_four_band_distill.py --work "${WORK}"
aws s3 cp --only-show-errors "${WORK}/dataset_index.json" "${EXPERIMENT_S3}/data/union-index.json"

export MODEL_PATH=/tmp/gemma4_distill_students/Qwen3-4B-Base-four-band
python - "${MODEL_PATH}" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-4B-Base", revision="906bfd4b4dc7f14ee4320094d8b41684abff8539", local_dir=sys.argv[1])
PY
export DATASET_INDEX="${WORK}/dataset_index.json" DISTILL_DIRECTION=q1p7b_base_all_to_4b
export EXPECTED_TEACHER_IDENTITY_SHA256="$(python - "${WORK}/views/emh/dataset_index.json" <<'PY'
import json,sys
sys.path.insert(0,'rl-distill-scripts/data')
from gemma4_distill_trace_schema import hash_json
print(hash_json(json.load(open(sys.argv[1]))['teacher']))
PY
)"
export EXPECTED_STUDENT_IDENTITY_SHA256="$(python - "${MODEL_PATH}" <<'PY'
import sys
sys.path.insert(0,'rl-distill-scripts/data')
from preflight_gemma4_topk_distill import _student_identity_sha256
print(_student_identity_sha256(sys.argv[1],None))
PY
)"
export EXPECTED_TRAIN_QUESTIONS=12000 EXPECTED_VALIDATION_QUESTIONS=1200
export EXPECTED_TRAIN_SAMPLES_PER_QUESTION=8 EXPECTED_VALIDATION_SAMPLES_PER_QUESTION=1
export NPROC_PER_NODE=4 NNODES=1 FSDP_TRANSFORMER_LAYER_CLS_TO_WRAP=Qwen3DecoderLayer
export PYTHON_BIN="${VENV}/bin/python" LOAD_DOTENV=false
export TRAIN_BATCH_SIZE=128 MICRO_BATCH_SIZE_PER_GPU=4 MAX_PADDED_TOKENS_PER_MICROBATCH=8192
export FULL_VOCAB_KL_CHUNK_SIZE=4096 TOPK_KL_TAIL_BUCKET=true
export LR=2e-6 LR_WARMUP_STEPS=100 LR_SCHEDULER_TYPE=linear MIN_LR_RATIO=0.1
export TOTAL_TRAINING_STEPS=1000 TOTAL_EPOCHS=100 TEST_FREQ=10 SAVE_FREQ=250
export CHECKPOINT_SAVE_CONTENTS='["model","optimizer","extra","hf_model"]'
export HF_PUSH_ENABLE=false REMOTE_CHECKPOINT_ENABLE=true
export REMOTE_CHECKPOINT_S3_URI="${EXPERIMENT_S3}/checkpoints"
export CKPTS_DIR="${WORK}/checkpoints" ROLLING_CHECKPOINT_FREQ=50
export ROLLING_HF_EXPORT=false ROLLING_HF_EXPORT_S3=false MAX_CKPT_TO_KEEP=1
export PROJECT_NAME=DAPO EXP_NAME=qwen3-1p7b-base-to-4b-base-four-bands-zero8-top128-tail
export WANDB_RUN_ID=q3-1p7base-to-4base-four-bands-zero8-20261106-s42 WANDB_RESUME=allow
export VERL_FAIL_ON_NONFINITE_GRAD=1 FSDP_OFFLOAD=false

# A one-update check exercises the new union and saves complete optimizer state.
# Its checkpoint never initializes the actual experiment.
if ! aws s3 ls "${EXPERIMENT_S3}/checks/canary_pass.json" >/dev/null 2>&1; then
  echo "FOUR_BAND_STAGE canary $(date -u +%FT%TZ)"
  canary_uri="${EXPERIMENT_S3}/canary"
  (
    export TOTAL_TRAINING_STEPS=1 LR_WARMUP_STEPS=0 LR_SCHEDULER_TYPE=constant
    export TEST_FREQ=1 SAVE_FREQ=1 ROLLING_CHECKPOINT_FREQ=0
    export CKPTS_DIR="${WORK}/canary" REMOTE_CHECKPOINT_S3_URI="${canary_uri}"
    export TRAIN_LOGGER='["console"]'
    bash rl-distill-scripts/gemma4_topk_distill_fsdp2.sh 2>&1 | tee "${WORK}/canary.log"
  )
  python rl-distill-scripts/scale_train/verify_qwen3_distill_canary.py \
    --log "${WORK}/canary.log" --s3-uri "${canary_uri}" --world-size 4 --output "${WORK}/canary_pass.json"
  aws s3 cp --only-show-errors "${WORK}/canary_pass.json" "${EXPERIMENT_S3}/checks/canary_pass.json"
fi
if ! aws s3 ls "${REMOTE_CHECKPOINT_S3_URI}/global_step_1000/_REMOTE_COMPLETE.json" >/dev/null 2>&1; then
  echo "FOUR_BAND_STAGE training $(date -u +%FT%TZ)"
  bash rl-distill-scripts/gemma4_topk_distill_fsdp2.sh
fi

echo "FOUR_BAND_STAGE accuracy32 $(date -u +%FT%TZ)"
EVAL_S3="${EXPERIMENT_S3}/accuracy32" EVAL_N=32 EVAL_TP=1 EVAL_OWN_NLL=true \
  bash rl-distill-scripts/scale_train/run_qwen3_passk32_evals_st.sh

echo "FOUR_BAND_STAGE forward_kl $(date -u +%FT%TZ)"
mkdir -p "${WORK}/kl"
jobs=()
for g in 0 1 2 3; do
  (
    steps=(0 250 500 750 1000)
    for ((i=g; i<${#steps[@]}; i+=4)); do
      step=${steps[$i]}
      dest="${EXPERIMENT_S3}/kl/step_${step}"
      if aws s3 ls "${dest}/summary.json" >/dev/null 2>&1; then continue; fi
      model="${MODEL_PATH}"
      if (( step > 0 )); then
        model="${WORK}/kl/models/step_${step}"
        aws s3 sync --only-show-errors "${REMOTE_CHECKPOINT_S3_URI}/global_step_${step}/huggingface/" "${model}/"
      fi
      out="${WORK}/kl/step_${step}"; mkdir -p "${out}"
      aws s3 sync --only-show-errors "${dest}/" "${out}/"
      CUDA_VISIBLE_DEVICES="${g}" python rl-distill-scripts/eval/eval_qwen3_trace_forward_kl.py \
        --model "${model}" --work "${WORK}" --output "${out}/summary.json"
      for file in summary.meta.json summary.rows.jsonl summary.json; do
        aws s3 cp --only-show-errors "${out}/${file}" "${dest}/${file}"
      done
    done
  ) &
  jobs+=($!)
done
rc=0; for job in "${jobs[@]}"; do wait "${job}" || rc=1; done
(( rc == 0 )) || exit 1
python - "${WORK}/COMPLETE.json" <<'PY'
import json,sys
from datetime import datetime,timezone
json.dump({'completed_at':datetime.now(timezone.utc).isoformat(),'steps':1000,'validation_bands':4,
           'accuracy_samples_per_question':32,'kl_teacher_samples_per_question':1},open(sys.argv[1],'w'))
PY
aws s3 cp --only-show-errors "${WORK}/COMPLETE.json" "${EXPERIMENT_S3}/COMPLETE.json"
echo "FOUR_BAND_COMPLETE $(date -u +%FT%TZ)"
