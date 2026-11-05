#!/usr/bin/env bash
# One ScaleTrain job of the EvoLM reproduction (run_evolm_st.sh). STAGE=data|cpt|sft; every other knob goes through EXTRA_ENV_VARS.
# Defaults: data 8 GPUs (the node's CPUs tokenize), cpt 8 GPUs, sft 4 GPUs; priority high, dedicated capacity (ALLOW_BORROWING=true
# for borrowed). Uploads the pinned EvoLM trainer tarball (git archive of /mnt/efs/jasonwei/evolm @ EVOLM_COMMIT) once.
#   STAGE=sft EXTRA_ENV_VARS="MODEL_SIZE=4B,SFT_BASE=zhenting/evolm-4B-320BT-cpt-MixedFW8FM42" bash launch_evolm_st.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
STAGE="${STAGE:?STAGE=data|cpt|sft}"
EVOLM_REPO="${EVOLM_REPO:-/mnt/efs/jasonwei/evolm}"; EVOLM_COMMIT="${EVOLM_COMMIT:-4ef1df97}"
EVOLM_CODE_URI="s3://scale-ml/genai/rl-distill/evolm/code/evolm-${EVOLM_COMMIT}-trainers.tar.gz"
if ! AWS_PROFILE="${AWS_PROFILE:-ml-worker}" aws s3 ls "${EVOLM_CODE_URI}" >/dev/null 2>&1; then
  git -C "${EVOLM_REPO}" archive --format=tar.gz -o "/tmp/evolm-${EVOLM_COMMIT}-trainers.tar.gz" "${EVOLM_COMMIT}" pretrain/lit-trainer finetune/llama-factory
  AWS_PROFILE="${AWS_PROFILE:-ml-worker}" aws s3 cp --only-show-errors "/tmp/evolm-${EVOLM_COMMIT}-trainers.tar.gz" "${EVOLM_CODE_URI}"
  echo "EVOLM_CODE ${EVOLM_CODE_URI} uploaded"
fi
case "${STAGE}" in data|cpt) gpus_default=8 ;; sft) gpus_default=4 ;; *) echo "STAGE must be data, cpt or sft" >&2; exit 2 ;; esac
ENV_VARS="STAGE=${STAGE},EVOLM_CODE_URI=${EVOLM_CODE_URI}"
[ -n "${EXTRA_ENV_VARS:-}" ] && ENV_VARS+=",${EXTRA_ENV_VARS}"
echo "LAUNCH_ENV ${ENV_VARS}"
BORROW_FLAG=""; [ "${ALLOW_BORROWING:-false}" = true ] && BORROW_FLAG="--allow-borrowing"
exec bash ../launch_st_with_code.sh --gpus-per-instance "${GPUS:-${gpus_default}}" --priority high ${BORROW_FLAG} --active-deadline-hours "${DEADLINE_HOURS:-72}" \
  --run-file evolm/run_evolm_st.sh --job-name "${JOB_NAME:-evolm-${STAGE}}" --env-vars "${ENV_VARS}" "$@"
