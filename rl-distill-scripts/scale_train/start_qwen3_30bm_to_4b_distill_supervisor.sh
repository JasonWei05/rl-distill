#!/usr/bin/env bash
# Supervised launch of launch_qwen3_30bm_to_4b_distill_st.sh: relaunched after preemption / failure / cancel; every relaunch resumes
# (trace shards and COMPLETE bundle on S3, newest complete distill checkpoint, finished evals skipped). A COMPLETED job = done; results
# under s3://scale-ml/genai/rl-distill/qwen3-30b-rl-distill-evals-v1/q30bm-medium-to-q4b-bs128-s1000-lr2e-6/step_*/summary.json.
#   bash start_qwen3_30bm_to_4b_distill_supervisor.sh      # stop: touch <state>/STOP; tmux kill-session -t rl-q3-30bm-dist-4b
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
IMG="${ST_IMAGE:-692474966980.dkr.ecr.us-west-2.amazonaws.com/scale_train/shared/training/tmp:20260829-002920.cd13c11a-e0f3-4f65-a74b-0e0c5d72d58a}"
TEACHER_SPEC="${TEACHER_SPEC:-q30bm-medium}"   # q30bh-hard: the 30B hard RL teacher (best step 410) -> 4B, hard-band traces + hard-val evals
STUDENT="${STUDENT:-q4b}"   # q1p7b: Qwen3-1.7B-Base student (GPUS=2), reusing the teacher's trace bundle
case "${STUDENT}" in q4b) stag=4b ;; q1p7b) stag=1p7b ;; *) echo "FATAL: STUDENT must be q4b|q1p7b" >&2; exit 2 ;; esac
case "${TEACHER_SPEC}" in
  q30bm-medium) name=q3-30bm-dist-${stag}; FAMILY=qwen3-30b-rl ;;
  q30bh-hard)   name=q3-30bh-dist-${stag}; FAMILY=qwen3-30b-rl ;;
  q4bm-medium)  name=q3-4bm-dist-${stag};  FAMILY=qwen3-4b-rl ;;   # 4B medium RL teacher (step 510), use STUDENT=q1p7b
  q4bh-hard)    name=q3-4bh-dist-${stag};  FAMILY=qwen3-4b-rl ;;   # 4B hard RL teacher (step 560), use STUDENT=q1p7b
  q30bvh-very_hard) name=q3-30bvh-dist-${stag}; FAMILY=qwen3-30b-rl ;;   # 30B very_hard RL teacher (step 460)
  q4bvh-very_hard)  name=q3-4bvh-dist-${stag};  FAMILY=qwen3-4b-rl ;;    # 4B very_hard RL teacher (step 620), use STUDENT=q1p7b
  q1p7b-base-all) name=q3-1p7bbase-dist-${stag}; FAMILY=qwen3-4b-base ;;   # untrained 1.7B base teacher, all bands -> use STUDENT=q4b (4B')
  q4b-base-all)   name=q3-4bbase-dist-${stag};   FAMILY=qwen3-4b-base ;;   # untrained 4B base teacher, all bands -> use STUDENT=q1p7b (1.7B')
  q0p6b-base-all) name=q3-0p6bbase-dist-${stag}; FAMILY=qwen3-0p6b-base ;;
  *) echo "FATAL: unsupported TEACHER_SPEC=${TEACHER_SPEC}" >&2; exit 2 ;;
esac
# Pin this run's code across retries, including after unrelated commits on the shared checkout.
CODE_REF="$(git rev-parse "${CODE_REF:-HEAD}")"
EVAL_S3=s3://scale-ml/genai/rl-distill/${FAMILY}-distill-evals-v1/${TEACHER_SPEC}-to-${STUDENT}-bs128-s1000-lr2e-6
# ScaleTrain can report a preempted borrowing pod as COMPLETED: done = all four eval summaries on S3, otherwise relaunch.
MARKERS=""
case "${TEACHER_SPEC}" in
  *-all) for s in 0 250 500 750 1000; do for b in easy medium hard; do MARKERS+=" --completion-marker-s3-uri ${EVAL_S3}/step_${s}/${b}/summary.json"; done; done ;;
  *) for s in 250 500 750 1000; do MARKERS+=" --completion-marker-s3-uri ${EVAL_S3}/step_${s}/summary.json"; done ;;
esac
if [[ ${TEACHER_SPEC} == q0p6b-base-all ]]; then
  for b in easy medium hard; do MARKERS+=" --completion-marker-s3-uri ${EVAL_S3}/teacher/${b}/summary.json"; done
fi
sup=".scale_train_supervisors/${name}-$(date -u +%Y%m%d)${SUP_TAG:-}"; mkdir -p "${sup}/pod-logs"; rm -f "${sup}/STOP"
tmux kill-session -t "=rl-${name}" 2>/dev/null || true
tmux new-session -d -s "rl-${name}" "env -u AWS_PROFILE python3 rl-distill-scripts/scale_train/supervise_borrowing_job.py --name ${name} \
  --relaunch-on-cancel --relaunch-on-failure --max-relaunches ${MAX_RELAUNCHES:-40} --quick-cancel-seconds 300 --max-quick-cancels 3 --failure-backoff-seconds ${FAILURE_BACKOFF_SECONDS:-900} --max-failure-backoff-seconds ${MAX_FAILURE_BACKOFF_SECONDS:-0} \
  --launch-log ${sup}/launch.log --monitor-log ${sup}/monitor.log --state-file ${sup}/state.json --stop-file ${sup}/STOP --pod-log-dir ${sup}/pod-logs${MARKERS}${INITIAL_JOB_ID:+ --initial-job-id ${INITIAL_JOB_ID}} \
  -- env CODE_REF=${CODE_REF} JOB_NAME=${name} TEACHER_SPEC=${TEACHER_SPEC} STUDENT=${STUDENT} GPUS=${GPUS:-4} ALLOW_BORROWING=${ALLOW_BORROWING:-true} EXTRA_ENV_VARS=${EXTRA_ENV_VARS:-} bash rl-distill-scripts/scale_train/launch_qwen3_30bm_to_4b_distill_st.sh --image ${IMG} 2>&1 | tee -a ${sup}/supervisor.out"
echo "started supervisor rl-${name} (state ${sup})"
