#!/usr/bin/env bash
# Supervised launch of launch_evolm_st.sh (one stage), relaunched after preemption / failure / cancel until the stage's COMPLETE.json
# exists: data -> evolm/cpt-data/<DATA_TAG>/, cpt -> evolm/cpt/<RUN_NAME>/, sft -> evolm/sft/<RUN_NAME>/ (tmux rl-evolm-<stage>-<RUN_NAME>).
#   STAGE=data bash start_evolm_supervisor.sh
#   STAGE=cpt  RUN_NAME=0.5B-320BT-cpt-MixedFW8FM42 EXTRA_ENV_VARS="MODEL_SIZE=0.5B" bash start_evolm_supervisor.sh
#   STAGE=sft  RUN_NAME=4B-320BT-cpt-MixedFW8FM42-sftep1-bs64-lr7.5e-6 \
#              EXTRA_ENV_VARS="MODEL_SIZE=4B,SFT_BASE=zhenting/evolm-4B-320BT-cpt-MixedFW8FM42" bash start_evolm_supervisor.sh
#   stop: touch <state>/STOP; tmux kill-session -t "=rl-<job name>" (the sanitized name the start line prints)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
IMG="${ST_IMAGE:-692474966980.dkr.ecr.us-west-2.amazonaws.com/scale_train/shared/training/tmp:20260829-002920.cd13c11a-e0f3-4f65-a74b-0e0c5d72d58a}"
STAGE="${STAGE:?STAGE=data|cpt|sft}"; ALLOW_BORROWING="${ALLOW_BORROWING:-false}"; E=s3://scale-ml/genai/rl-distill/evolm
case "${STAGE}" in
  data) DATA_TAG="${DATA_TAG:-mixedfw8fm42-llama2-v1}"; name="evolm-data-${DATA_TAG}"; MARKER="${E}/cpt-data/${DATA_TAG}/COMPLETE.json"; extra="DATA_TAG=${DATA_TAG}" ;;
  cpt|sft) RUN_NAME="${RUN_NAME:?RUN_NAME required (the S3 prefix under evolm/${STAGE}/)}"; name="evolm-${STAGE}-${RUN_NAME}"
           MARKER="${E}/${STAGE}/${RUN_NAME}/COMPLETE.json"; extra="RUN_NAME=${RUN_NAME}" ;;
  *) echo "FATAL: STAGE must be data, cpt or sft" >&2; exit 2 ;;
esac
[ -n "${EXTRA_ENV_VARS:-}" ] && extra+=",${EXTRA_ENV_VARS}"
# ScaleTrain / k8s job names: lowercase alphanumerics and '-' only (a '.' or capital in RUN_NAME makes the launcher fail)
job_name="$(printf '%s' "${name}" | tr 'A-Z' 'a-z' | tr -c 'a-z0-9-' '-' | cut -c1-50)"; job_name="${job_name%-}"
sup=".scale_train_supervisors/${name}-$(date -u +%Y%m%d)${SUP_TAG:-}"; mkdir -p "${sup}/pod-logs"; rm -f "${sup}/STOP"
CODE_REF="$(git rev-parse --short=8 "${CODE_REF:-HEAD}")"
tmux kill-session -t "=rl-${job_name}" 2>/dev/null || true
tmux new-session -d -s "rl-${job_name}" "env -u AWS_PROFILE python3 rl-distill-scripts/scale_train/supervise_borrowing_job.py --name ${name} ${INITIAL_JOB_ID:+--initial-job-id ${INITIAL_JOB_ID}} \
  --relaunch-on-cancel --relaunch-on-failure --max-relaunches ${MAX_RELAUNCHES:-20} --quick-cancel-seconds 300 --max-quick-cancels 3 --failure-backoff-seconds ${FAILURE_BACKOFF_SECONDS:-900} --max-failure-backoff-seconds ${MAX_FAILURE_BACKOFF_SECONDS:-3600} \
  --launch-log ${sup}/launch.log --monitor-log ${sup}/monitor.log --state-file ${sup}/state.json --stop-file ${sup}/STOP --pod-log-dir ${sup}/pod-logs \
  --completion-marker-s3-uri ${MARKER} \
  -- env CODE_REF=${CODE_REF} STAGE=${STAGE} ALLOW_BORROWING=${ALLOW_BORROWING} GPUS=${GPUS:-} DEADLINE_HOURS=${DEADLINE_HOURS:-72} JOB_NAME=${job_name} EXTRA_ENV_VARS=${extra} \
  bash rl-distill-scripts/scale_train/evolm/launch_evolm_st.sh --image ${IMG} 2>&1 | tee -a ${sup}/supervisor.out"
echo "started supervisor rl-${job_name} (state ${sup}, done when ${MARKER} exists, code ${CODE_REF})"
