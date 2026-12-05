#!/usr/bin/env bash
# Collect off-policy top-128 teacher traces from a COMPLETED difficulty-band RL
# checkpoint, over the exact training/validation data that checkpoint trained on.
#
# Per checkpoint: 8 responses per training question + 1 response per validation
# question, at training sampling (temp 1.0 / top-p 1.0 / top-k -1), rendered with
# the RL few-shot template, capturing token ids + top-128 teacher logprobs.
#
# Teacher weights come from each checkpoint's Hub export (step_NNNNNN/ subdir, pinned to an
# immutable commit; TEACHER_SOURCE=s3 uses the S3 full checkpoints instead). Source data comes
# from the same 26B-band datasets the RL runs used. Reuses generate_gemma4_distill_traces.py
# and the RL data-prep unchanged.

set -euo pipefail

# Everything below runs inside main() so bash parses the WHOLE file before executing any of it.
# Bash otherwise reads a script incrementally by byte offset, so editing this file while an
# instance is running (hours-long collections) corrupts that instance: an edit that grew earlier
# lines made a running collection resume mid-line ("log_path: unbound variable") and fail after
# a completed train split.
main() {

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

TRACE_SPEC="${TRACE_SPEC:?TRACE_SPEC is required}"
# run_key = full-checkpoint subdir; band = dataset band; best_step = checkpoint step.
TEACHER_HF_REPO=""  # set for teachers whose best export lives on the Hub instead of S3
TEACHER_HF_REVISION=""  # immutable commit sha of that export (rolling repos prune old steps from main)
case "${TRACE_SPEC}" in
  # Every teacher is fetched from its Hub export (step_NNNNNN/ subdir), so a node only needs HF
  # access. The e4b/12b/26b-easy exports are the S3 full checkpoints' actor/huggingface dirs
  # re-uploaded by scale_train/upload_fullckpt_to_hf.py; set TEACHER_SOURCE=s3 to pull those
  # from S3 instead. Best steps = W&B val mean@16 peaks.
  e4b-easy)   RUN_KEY=e4b-easy;       BAND=easy;   BEST_STEP=100; DIRECTION=e4b_easy_to_e2b; TEACHER_HF_REPO=JWei05/DAPO-gemma4-e4b-PT-DeepScaleR-gemma26b-easy-seed42-26b-bands-es5; TEACHER_HF_REVISION=345beec132e3e38922b21fd7b648d002dc4d333d ;;
  e4b-medium) RUN_KEY=e4b-medium;     BAND=medium; BEST_STEP=90;  DIRECTION=e4b_medium_to_e2b; TEACHER_HF_REPO=JWei05/DAPO-gemma4-e4b-PT-DeepScaleR-gemma26b-medium-seed42-26b-bands-es5; TEACHER_HF_REVISION=5f90d25e193d5071d74975793c20d4ac10fc733f ;;
  e4b-hard)   RUN_KEY=e4b-hard;       BAND=hard;   BEST_STEP=120; DIRECTION=e4b_hard_to_e2b; TEACHER_HF_REPO=JWei05/DAPO-gemma4-e4b-PT-DeepScaleR-gemma26b-hard-seed42-26b-bands-es5; TEACHER_HF_REVISION=627bd9d825ffdab1552fb3bbc1af410a8d2ac0a1 ;;
  12b-easy)   RUN_KEY=12b-easy;       BAND=easy;   BEST_STEP=70;  DIRECTION=12b_easy_to_e2b; TEACHER_HF_REPO=JWei05/DAPO-gemma4-12b-PT-DeepScaleR-gemma26b-easy-seed42-26b-bands-es5; TEACHER_HF_REVISION=372aa8417b09121984d8b66915e032038de20f91 ;;
  12b-medium) RUN_KEY=12b-medium;     BAND=medium; BEST_STEP=120; DIRECTION=12b_medium_to_e2b; TEACHER_HF_REPO=JWei05/DAPO-gemma4-12b-PT-DeepScaleR-gemma26b-medium-seed42-26b-bands-es5; TEACHER_HF_REVISION=485326ce84d0256ada73aaf2b69349b6d562068b ;;
  12b-hard)   RUN_KEY=12b-hard;       BAND=hard;   BEST_STEP=140; DIRECTION=12b_hard_to_e2b; TEACHER_HF_REPO=JWei05/DAPO-gemma4-12b-PT-DeepScaleR-gemma26b-hard-seed42-26b-bands-es5; TEACHER_HF_REVISION=162d85023909fe4649061d2933e633f55a86d644 ;;
  26b-easy)   RUN_KEY=26b-a4b-easy;   BAND=easy;   BEST_STEP=80;  DIRECTION=26b_easy_to_e2b; TEACHER_HF_REPO=JWei05/DAPO-gemma4-26b-a4b-PT-DeepScaleR-gemma26b-easy-seed42-26b-bands-es5; TEACHER_HF_REVISION=f72b7fc8af90e5f345a30f4fb0e4544258120879 ;;
  # Runs continued off-cluster / rerun locally (Hub exports only).
  e2b-easy)   RUN_KEY=e2b-easy;       BAND=easy;   BEST_STEP=130; DIRECTION=e2b_easy_to_e2b; TEACHER_HF_REPO=JWei05/DAPO-gemma4-e2b-PT-DeepScaleR-gemma26b-easy-seed42-local2gpu; TEACHER_HF_REVISION=c82460136fb16c36ff91dd2a489fba9332b52432 ;;
  e2b-medium) RUN_KEY=e2b-medium;     BAND=medium; BEST_STEP=240; DIRECTION=e2b_medium_to_e2b; TEACHER_HF_REPO=JWei05/DAPO-gemma4-e2b-PT-DeepScaleR-gemma26b-medium-seed42-local2gpu; TEACHER_HF_REVISION=497e7964f98bb6d825e4c7fcc95d75fa928a6d83 ;;
  e2b-hard)   RUN_KEY=e2b-hard;       BAND=hard;   BEST_STEP=190; DIRECTION=e2b_hard_to_e2b; TEACHER_HF_REPO=JWei05/DAPO-gemma4-e2b-PT-DeepScaleR-gemma26b-hard-seed42-local2gpu; TEACHER_HF_REVISION=59762d43bf94b6938d2e560e1fdbfdbf0d3f9e4c ;;
  26b-medium) RUN_KEY=26b-a4b-medium; BAND=medium; BEST_STEP=140; DIRECTION=26b_medium_to_e2b; TEACHER_HF_REPO=JWei05/DAPO-gemma4-26b-a4b-PT-DeepScaleR-gemma26b-medium-seed42-26b-bands-es5; TEACHER_HF_REVISION=4da4c943785fa0549b647a5f9736047047b44702 ;;
  26b-hard)   RUN_KEY=26b-a4b-hard;   BAND=hard;   BEST_STEP=180; DIRECTION=26b_hard_to_e2b; TEACHER_HF_REPO=JWei05/DAPO-gemma4-26b-a4b-PT-DeepScaleR-gemma26b-hard-seed42-teacher-step180; TEACHER_HF_REVISION=e5329d14a3a5fdbf48d7e22a8508625c33502694 ;;  # frozen copy of the rolling repo's step 180 (same LFS shas); the rolling repo prunes/squashes
  # Untrained E4B base as the teacher (pre-training control: small base -> 12b/26b students). The Hub repo
  # holds the model at its root (no step_NNNNNN/ subdir); 16 samples per training question by default.
  e4b-base-medium) RUN_KEY=e4b-base; BAND=medium; BEST_STEP=0; DIRECTION=e4b_base_medium_to_12b_26b; TEACHER_HF_REPO=google/gemma-4-E4B; TEACHER_HF_REVISION=411aa17b749aa952df1359d2dcea73917a544d9a; TEACHER_HF_ROOT=1 ;;
  e4b-base-hard)   RUN_KEY=e4b-base; BAND=hard;   BEST_STEP=0; DIRECTION=e4b_base_hard_to_12b_26b;   TEACHER_HF_REPO=google/gemma-4-E4B; TEACHER_HF_REVISION=411aa17b749aa952df1359d2dcea73917a544d9a; TEACHER_HF_ROOT=1 ;;
  # RL on top of the E4B-base-distilled 12B (docs/GEMMA4_RESULTS.md; best val mean@16 0.497 @ step 190) as the
  # teacher for an E4B-base student under the §9 recipe (16 train samples). RUN_KEY is the S3 run prefix, so TEACHER_SOURCE=s3
  # reads the verified full checkpoint (…-rl-full-checkpoints/<RUN_KEY>/global_step_190/actor/huggingface); the Hub repo
  # (steps 170-240, pinned) is the fallback.
  12bd-medium) RUN_KEY=12b-medium-from-e4bbase-distill-es5; BAND=medium; BEST_STEP=190; DIRECTION=12bd_medium_to_e4b; TEACHER_HF_REPO=JWei05/DAPO-gemma4-12b-PT-DeepScaleR-gemma26b-medium-seed42-from-e4bbase-distill-es5; TEACHER_HF_REVISION=ed5457f617ecc7288fd429a3fcd619b062d62359; FULL_CHECKPOINT_S3_BASE="${FULL_CHECKPOINT_S3_BASE:-s3://scale-ml/genai/rl-distill/gemma4-12b-from-e4bbase-distill-rl-full-checkpoints}" ;;
  # Untrained-12B medium RL, patience-4 RESUME (§9.0h): best step 140 (val 0.5271) lives only in the 4-rank -local4 S3 prefix
  # (no Hub copy) -> TEACHER_SOURCE=s3 is mandatory. 16 train samples (§9 recipe) for an E4B-base student.
  12br-medium) RUN_KEY=12b-medium-local4; BAND=medium; BEST_STEP=140; DIRECTION=12b_medium_r140_to_e4b; TEACHER_HF_REPO=""; TEACHER_HF_REVISION="" ;;
  # RL (§9.0i) on the tail-bucket on-policy-distilled 12B student: best step 100 (val 0.444), S3 full checkpoints only -> TEACHER_SOURCE=s3.
  12bo-medium) RUN_KEY=12b-medium-from-onpolicy-bkt50-es5; BAND=medium; BEST_STEP=100; DIRECTION=12bo_medium_r100_to_e4b; TEACHER_HF_REPO=""; TEACHER_HF_REVISION=""; FULL_CHECKPOINT_S3_BASE="${FULL_CHECKPOINT_S3_BASE:-s3://scale-ml/genai/rl-distill/gemma4-12b-from-onpolicy-bkt50-rl-full-checkpoints}" ;;
  # 2026-09-21 (§9.0o): the two 26B-A4B medium RL teachers stopped at the 5-h mark. BEST_STEP comes from the run's early-stopping state at stop time
  # (BEST_STEP_OVERRIDE, required); S3 full checkpoints only (TEACHER_SOURCE=s3; permanent every 10 steps carry actor/huggingface). 16 train samples.
  26bd-medium) RUN_KEY=26b-a4b-medium-from-e4bbase-distill-es5; BAND=medium; BEST_STEP="${BEST_STEP_OVERRIDE:?BEST_STEP_OVERRIDE required for 26bd-medium}"; DIRECTION=26bd_medium_to_e4b; TEACHER_HF_REPO=""; TEACHER_HF_REVISION=""; FULL_CHECKPOINT_S3_BASE="${FULL_CHECKPOINT_S3_BASE:-s3://scale-ml/genai/rl-distill/gemma4-26b-from-e4bbase-distill-rl-full-checkpoints}" ;;
  26bw-medium) RUN_KEY=26b-a4b-medium-ws140; BAND=medium; BEST_STEP="${BEST_STEP_OVERRIDE:?BEST_STEP_OVERRIDE required for 26bw-medium}"; DIRECTION=26bw_medium_to_e4b; TEACHER_HF_REPO=""; TEACHER_HF_REVISION=""; FULL_CHECKPOINT_S3_BASE="${FULL_CHECKPOINT_S3_BASE:-s3://scale-ml/genai/rl-distill/gemma4-difficulty-s42-20260819-full-checkpoints}" ;;
  # Untrained Qwen3-4B-Base as the teacher for a Qwen3-30B-A3B-Base student (Qwen analogue of e4b-base-*), on the
  # Qwen3-30B-defined bands (JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k); 16 samples per training question.
  q4b-base-medium) RUN_KEY=qwen3-4b-base; BAND=medium; BEST_STEP=0; DIRECTION=q4b_base_medium_to_30b; TEACHER_HF_REPO=Qwen/Qwen3-4B-Base; TEACHER_HF_REVISION=906bfd4b4dc7f14ee4320094d8b41684abff8539; TEACHER_HF_ROOT=1 ;;
  q4b-base-hard)   RUN_KEY=qwen3-4b-base; BAND=hard;   BEST_STEP=0; DIRECTION=q4b_base_hard_to_30b;   TEACHER_HF_REPO=Qwen/Qwen3-4B-Base; TEACHER_HF_REVISION=906bfd4b4dc7f14ee4320094d8b41684abff8539; TEACHER_HF_ROOT=1 ;;
  # Pre-training-vs-RL ablation (PROGRESS_LOG 2026-10-26): untrained base teachers on the UNION of the easy + medium + hard train
  # splits (BAND=all: 9000 train q, 900 val q), 8 samples per training question; students = the other base (4B' / 1.7B').
  # Untrained Gemma 4 12B PT base as teacher on the union of the easy + medium + hard 26B-PT bands (BAND=all: 9000 train q x 8 samples,
  # 900 val q x 1), student = the E4B base (E4B' pre-training ablation of the medium E4B/12B case, PROGRESS_LOG 2026-10-27).
  12b-base-all) RUN_KEY=12b-base; BAND=all; BEST_STEP=0; DIRECTION=12b_base_all_to_e4b; TEACHER_HF_REPO=google/gemma-4-12B; TEACHER_HF_REVISION=023679ed352de9bb66cc873c9009ce3482585c08; TEACHER_HF_ROOT=1 ;;
  q0p6b-base-all) RUN_KEY=qwen3-0.6b-base; BAND=all; BEST_STEP=0; DIRECTION=q0p6b_base_all_to_1p7b; TEACHER_HF_REPO=Qwen/Qwen3-0.6B-Base; TEACHER_HF_REVISION=da87bfb608c14b7cf20ba1ce41287e8de496c0cd; TEACHER_HF_ROOT=1 ;;
  q1p7b-base-all) RUN_KEY=qwen3-1.7b-base; BAND=all; BEST_STEP=0; DIRECTION=q1p7b_base_all_to_4b; TEACHER_HF_REPO=Qwen/Qwen3-1.7B-Base; TEACHER_HF_REVISION=ea980cb0a6c2ae4b936e82123acc929f1cec04c1; TEACHER_HF_ROOT=1 ;;
  q1p7b-base-veryhard-zero8) RUN_KEY=qwen3-1.7b-base; BAND=very_hard; BEST_STEP=0; DIRECTION=q1p7b_base_all_to_4b; TEACHER_HF_REPO=Qwen/Qwen3-1.7B-Base; TEACHER_HF_REVISION=ea980cb0a6c2ae4b936e82123acc929f1cec04c1; TEACHER_HF_ROOT=1; DIFFICULTY_DATASET_REVISION=5b9063e8f07fe022af825465038b9979ff8aebec ;;
  q4b-base-all)   RUN_KEY=qwen3-4b-base;   BAND=all; BEST_STEP=0; DIRECTION=q4b_base_all_to_1p7b; TEACHER_HF_REPO=Qwen/Qwen3-4B-Base;   TEACHER_HF_REVISION=906bfd4b4dc7f14ee4320094d8b41684abff8539; TEACHER_HF_ROOT=1 ;;
  # Qwen3-30B-A3B-Base medium RL (es5 run: early stop @420, best val mean@16 0.7575 @ step 320) as the teacher for a Qwen3-4B-Base
  # student; S3 full checkpoint only (permanent every 10 steps carries actor/huggingface). 16 train samples.
  q30bm-medium) RUN_KEY=qwen30b-medium-es5; BAND=medium; BEST_STEP=320; DIRECTION=q30bm_medium_r320_to_4b; TEACHER_HF_REPO=""; TEACHER_HF_REVISION=""; FULL_CHECKPOINT_S3_BASE="${FULL_CHECKPOINT_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-30b-a3b-base-rl-full-checkpoints}" ;;
  # Qwen3-30B-A3B-Base hard RL (es5 run, still training at 450/500 on 2026-10-09; best val mean@16 0.6252 @ step 410 at that time) as the
  # teacher for a Qwen3-4B-Base student; S3 full checkpoint only. 16 train samples.
  q30bh-hard) RUN_KEY=qwen30b-hard-es5; BAND=hard; BEST_STEP=410; DIRECTION=q30bh_hard_r410_to_4b; TEACHER_HF_REPO=""; TEACHER_HF_REVISION=""; FULL_CHECKPOINT_S3_BASE="${FULL_CHECKPOINT_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-30b-a3b-base-rl-full-checkpoints}" ;;
  # Qwen3-4B-Base medium / hard RL (es5 runs: best val mean@16 0.6581 @ 510 / 0.4117 @ 560) as teachers for a Qwen3-1.7B-Base student;
  # S3 full checkpoints only (RUN_KEY is the S3 run prefix under the 4B full-checkpoint base). 16 train samples.
  q4bm-medium) RUN_KEY=qwen30b-medium-es5; BAND=medium; BEST_STEP=510; DIRECTION=q4bm_medium_r510_to_1p7b; TEACHER_HF_REPO=""; TEACHER_HF_REVISION=""; FULL_CHECKPOINT_S3_BASE="${FULL_CHECKPOINT_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-4b-base-rl-full-checkpoints}" ;;
  q4bh-hard)   RUN_KEY=qwen30b-hard-es5;   BAND=hard;   BEST_STEP=560; DIRECTION=q4bh_hard_r560_to_1p7b;   TEACHER_HF_REPO=""; TEACHER_HF_REVISION=""; FULL_CHECKPOINT_S3_BASE="${FULL_CHECKPOINT_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-4b-base-rl-full-checkpoints}" ;;
  # very_hard band RL (es5 runs incl. the +100-step continuations): 30B best val mean@16 0.3946 @ 460 (early stop @550), 4B best 0.2444
  # @ 620 (early stop @700); S3 full checkpoints only. 16 train samples.
  q30bvh-very_hard) RUN_KEY=qwen30b-very_hard-es5; BAND=very_hard; BEST_STEP=460; DIRECTION=q30bvh_very_hard_r460_to_4b; TEACHER_HF_REPO=""; TEACHER_HF_REVISION=""; FULL_CHECKPOINT_S3_BASE="${FULL_CHECKPOINT_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-30b-a3b-base-rl-full-checkpoints}" ;;
  # v2-data IcePop RL teacher (qwen3-v2-icepop-20261109, q3-4b-v2ip-very_hard-mb256, best val 0.410 @ step 270): its published best_hf,
  # the exact teacher of the q3-opdip-4b-very_hard-mb256-to-1p7b OPD run; prompts = the pinned v2 very_hard split (QWEN_V2_DATA=1).
  q4bv2vh-ip256) RUN_KEY=qwen3-v2ip-4b-very_hard-mb256; BAND=very_hard; BEST_STEP=270; DIRECTION=q4bv2vh_ip256_to_1p7b; TEACHER_HF_REPO=""; TEACHER_HF_REVISION=""; QWEN_V2_DATA=1; TEACHER_S3_URI="${TEACHER_S3_URI:-s3://scale-ml/genai/rl-distill/qwen3-v2-icepop-20261109/artifacts/q3-4b-v2ip-very_hard-mb256-g16-s42/best_hf}" ;;
  q4bvh-very_hard)  RUN_KEY=qwen30b-very_hard-es5; BAND=very_hard; BEST_STEP=620; DIRECTION=q4bvh_very_hard_r620_to_1p7b; TEACHER_HF_REPO=""; TEACHER_HF_REVISION=""; FULL_CHECKPOINT_S3_BASE="${FULL_CHECKPOINT_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-4b-base-rl-full-checkpoints}" ;;
  *)
    echo "FATAL: unsupported TRACE_SPEC=${TRACE_SPEC}" >&2
    exit 2
    ;;
esac
TEACHER_HF_ROOT="${TEACHER_HF_ROOT:-0}"
# Prompt contract + source data per model family (Gemma 4: 12-shot template, turn-string stops, 26B-PT bands; Qwen3 base:
# 0-shot native ChatML with the boxed instruction already appended by the data prep, token-id stops, Qwen3-30B bands).
if [[ ${RUN_KEY} == qwen3-* || ${RUN_KEY} == qwen30b-* ]]; then
  CHAT_TEMPLATE="${PROJECT_ROOT}/rl-distill-scripts/data/qwen3_base_native_chat.jinja"
  STOP_STRINGS='\nHuman:,\nuser\n'
  STOP_TOKEN_IDS=151645,151643,151644   # <|im_end|>, <|endoftext|> (eos), <|im_start|>
  VOCAB_ARGS=(--restrict-to-tokenizer-vocab)   # LM head is padded past the tokenizer; never sample/record padding ids
  DATA_PREP_SCRIPT=rl-distill-scripts/data/prepare_deepscaler_qwen3_30b_difficulty_rl_data.py; DATA_PREFIX=deepscaler_qwen3_30b
  DEFAULT_DATASET_REPO=JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k; DEFAULT_DATASET_REVISION=be4dcd8b1fad7d5eb7bf721f0210baf78277aaa9
  # very_hard was added in a later dataset commit (the data prep reads it from there too)
  [[ ${BAND} == very_hard ]] && DEFAULT_DATASET_REVISION=9bec69ca0c432e6286cafdf8b26b4c6aa737084e
  # v2 bands (the IcePop r2 sweep data): pinned v2 repo + its own prep script; validation file is named by its repeat count
  if [[ ${QWEN_V2_DATA:-0} == 1 ]]; then
    DATA_PREP_SCRIPT=rl-distill-scripts/data/prepare_deepscaler_qwen3_30b_difficulty_v2_rl_data.py; DATA_PREFIX=deepscaler_qwen3_30b_v2
    DEFAULT_DATASET_REPO=JWei05/DeepScaleR-Easy-Medium-Hard-Qwen3-30B-A3B-Base-10k-v2; DEFAULT_DATASET_REVISION=c958fae5adcca989ce6e6eefbe033dc89b2ee12d
    VALIDATION_FILE_SUFFIX=val300_x1
  fi
else
  CHAT_TEMPLATE="${PROJECT_ROOT}/rl-distill-scripts/data/gemma3_it_fewshot_math.jinja"
  STOP_STRINGS='<end_of_turn>,<start_of_turn>'
  STOP_TOKEN_IDS=
  VOCAB_ARGS=()
  DATA_PREP_SCRIPT=rl-distill-scripts/data/prepare_deepscaler_gemma4_26b_difficulty_rl_data.py; DATA_PREFIX=deepscaler_gemma4_26b
  DEFAULT_DATASET_REPO=JWei05/DeepScaleR-Easy-Medium-Hard-Gemma-26B-PT-10k; DEFAULT_DATASET_REVISION=a0ba3c3dc07c7bc27e901670ceb1a0b0ceeaa8db
fi

# TEACHER_SOURCE=s3 pulls the e4b/12b/26b-easy teachers from the S3 full checkpoints instead
# of their Hub re-uploads (same weights, same content hash; only for boxes with S3 access).
if [[ ${TEACHER_SOURCE:-hf} == s3 ]]; then
  case "${RUN_KEY}" in e4b-easy|e4b-medium|e4b-hard|12b-*|26b-a4b-easy) TEACHER_HF_REPO="" ;; esac
fi
FULL_CHECKPOINT_S3_BASE="${FULL_CHECKPOINT_S3_BASE:-s3://scale-ml/genai/rl-distill/gemma4-difficulty-s42-20260819-full-checkpoints}"
TEACHER_S3_URI="${TEACHER_S3_URI:-${FULL_CHECKPOINT_S3_BASE}/${RUN_KEY}/global_step_${BEST_STEP}/actor/huggingface}"
DIFFICULTY_DATASET_REPO="${DIFFICULTY_DATASET_REPO:-${DEFAULT_DATASET_REPO}}"
DIFFICULTY_DATASET_REVISION="${DIFFICULTY_DATASET_REVISION:-${DEFAULT_DATASET_REVISION}}"

export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-west-2}"
export AWS_REGION="${AWS_REGION:-us-west-2}"
# Off ScaleTrain (i.e. on a dev box) the bare EC2 instance role (ec2-ml-worker)
# can read but NOT s3:PutObject to the trace bucket; the ml-worker profile assumes
# a role that can. Adopt it only when it exists and nothing is already set, so
# ScaleTrain pods (which have their own creds and no such profile) are unaffected.
if [[ -z "${AWS_PROFILE:-}" ]] && aws configure list-profiles 2>/dev/null | grep -qx ml-worker; then
  export AWS_PROFILE=ml-worker
fi

if [[ -f .env ]]; then set -a; source .env; set +a; fi

export PATH="${HOME}/.local/bin:/root/.local/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi
export VENV="${VENV:-/tmp/.venv-gemma4}"
export GEMMA4_CUDA_VARIANT="${GEMMA4_CUDA_VARIANT:-cu129}"
if [[ ! -x ${VENV}/bin/python ]]; then
  VENV="${VENV}" GEMMA4_CUDA_VARIANT="${GEMMA4_CUDA_VARIANT}" bash rl-distill-scripts/setup_env_gemma4.sh
fi
source "${VENV}/bin/activate"
export PATH="${VENV}/bin:${PATH}"
# Keep vLLM/FlashInfer JIT + autotune caches on local disk: on a loaded shared box
# the default (~/.cache/vllm on EFS) stalls in NFS RPC waits during kernel warmup.
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/tmp/vllm-cache-${USER}}"
if [[ -x /usr/local/cuda/bin/nvcc ]]; then
  export CUDA_HOME="${CUDA_HOME:-$(readlink -f /usr/local/cuda)}"
elif [[ -x /usr/local/cuda-12.9/bin/nvcc ]]; then
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
fi
if [[ -n ${CUDA_HOME:-} && -x ${CUDA_HOME}/bin/nvcc ]]; then
  export PATH="${CUDA_HOME}/bin:${PATH}"
fi
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/rl-distill-scripts/data:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/tmp/hf_cache_${TRACE_SPEC}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/tmp/vllm_cache_${TRACE_SPEC}}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache_${TRACE_SPEC}}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-TRITON_ATTN}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

# --- Teacher: the completed checkpoint's consolidated HF model (Hub export, or S3) ---
MODEL_DIR="${MODEL_DIR:-/tmp/gemma4_trace_models/${TRACE_SPEC}}"
mkdir -p "${MODEL_DIR}"
if [[ -n ${TEACHER_HF_REPO} ]]; then
  if [[ ${TEACHER_HF_ROOT} == 1 ]]; then
    TEACHER_HF_SUBDIR=""   # base-model repo: weights at the repo root, no step_NNNNNN/ subdir
    TEACHER_SOURCE_URI="hf://${TEACHER_HF_REPO}"
    TEACHER_SOURCE_SUBFOLDER="."
  else
    TEACHER_HF_SUBDIR="$(printf 'step_%06d' "${BEST_STEP}")"
    TEACHER_SOURCE_URI="hf://${TEACHER_HF_REPO}/${TEACHER_HF_SUBDIR}"
    TEACHER_SOURCE_SUBFOLDER="${TEACHER_HF_SUBDIR}"
  fi
  echo "TEACHER_DOWNLOAD spec=${TRACE_SPEC} hf=${TEACHER_SOURCE_URI} revision=${TEACHER_HF_REVISION:-main}"
  # Pull only the best-step subdir (or, for a base model, the repo-root model/tokenizer/processor files),
  # onto local disk (not the EFS HF cache), then flatten it into MODEL_DIR so the rest of the pipeline
  # is source-agnostic.
  "${VENV}/bin/python" - "${TEACHER_HF_REPO}" "${TEACHER_HF_SUBDIR}" "${MODEL_DIR}" "${TEACHER_HF_REVISION:-main}" <<'PY'
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

repo, subdir, model_dir, revision = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
if subdir:
    patterns, src = [f"{subdir}/*"], subdir
else:
    patterns, src = ["*.json", "*.safetensors", "*.jinja", "*.model", "*.txt"], "."
staged = Path(snapshot_download(repo, revision=revision, allow_patterns=patterns, local_dir=str(model_dir.with_name(model_dir.name + "_hf"))))
for path in (staged / src).iterdir():
    if path.is_file():
        shutil.copy2(path, model_dir / path.name)
PY
else
  TEACHER_SOURCE_URI="${TEACHER_S3_URI}"
  TEACHER_SOURCE_SUBFOLDER="actor/huggingface"
  echo "TEACHER_DOWNLOAD spec=${TRACE_SPEC} s3=${TEACHER_S3_URI}"
  aws s3 cp --recursive --only-show-errors "${TEACHER_S3_URI}" "${MODEL_DIR}"
fi
if [[ ! -f ${MODEL_DIR}/config.json ]]; then
  echo "FATAL: teacher HF model missing config.json after S3 download (${MODEL_DIR})" >&2
  exit 2
fi

# Some actor exports (the 12b runs) omit processor_config.json. vLLM needs it to build the
# unified (text+vision+audio) Gemma 4 model, which is exactly how the RL rollout served these
# checkpoints. Never fall back to a text-only architecture override: it mis-maps the
# multimodal rows of the LM head, inflating their logits (stealing softmax mass from the real
# tokens, i.e. corrupting the top-k logprobs) and leaking <image|> into most responses. The
# base model's processor_config is byte-compatible (identical multimodal token ids). Added
# before the content hash, which covers weights only, so the teacher identity is unchanged.
if [[ ${RUN_KEY} != qwen3-* && ${RUN_KEY} != qwen30b-* && ! -f ${MODEL_DIR}/processor_config.json ]]; then   # Qwen3 is text-only
  case "${RUN_KEY}" in
    e2b-*)     BASE_MODEL_REPO=google/gemma-4-E2B ;;
    e4b-*)     BASE_MODEL_REPO=google/gemma-4-E4B ;;
    12b-*)     BASE_MODEL_REPO=google/gemma-4-12B ;;
    26b-a4b-*) BASE_MODEL_REPO=google/gemma-4-26B-A4B ;;
    *) echo "FATAL: no base-model repo mapping for RUN_KEY=${RUN_KEY}" >&2; exit 2 ;;
  esac
  echo "PROCESSOR_CONFIG_PROVISION spec=${TRACE_SPEC} from=${BASE_MODEL_REPO}"
  "${VENV}/bin/python" - "${BASE_MODEL_REPO}" "${MODEL_DIR}" <<'PY'
import shutil
import sys

from huggingface_hub import hf_hub_download

repo, model_dir = sys.argv[1], sys.argv[2]
shutil.copy(hf_hub_download(repo, "processor_config.json"), f"{model_dir}/processor_config.json")
PY
fi
TEACHER_CONTENT_SHA256="$(${VENV}/bin/python - "${MODEL_DIR}" <<'PY'
import sys
from pathlib import Path

from gemma4_model_identity import inspect_local_hf_model

print(inspect_local_hf_model(Path(sys.argv[1])).weight_content_sha256)
PY
)"
if [[ ! ${TEACHER_CONTENT_SHA256} =~ ^[0-9a-f]{64}$ ]]; then
  echo "FATAL: invalid teacher content hash: ${TEACHER_CONTENT_SHA256}" >&2
  exit 2
fi

# --- Source: the band's training + validation data (same as RL) ---
GLOBAL_SEED="${GLOBAL_SEED:-42}"
case "${TRACE_SPEC}" in e4b-base-*|q4b-base-*|q30bm-*|q30bh-*|q4bm-*|q4bh-*|12bd-*|12br-*|12bo-*|26bd-*|26bw-*) TRAIN_SAMPLES_PER_QUESTION="${TRAIN_SAMPLES_PER_QUESTION:-16}" ;; *) TRAIN_SAMPLES_PER_QUESTION="${TRAIN_SAMPLES_PER_QUESTION:-8}" ;; esac
VALIDATION_SAMPLES_PER_QUESTION="${VALIDATION_SAMPLES_PER_QUESTION:-1}"
PROMPTS_PER_SHARD="${PROMPTS_PER_SHARD:-8}"
ROW_GROUP_ROWS="${ROW_GROUP_ROWS:-2}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.88}"
# Workers = GPUs / TP. 26B-A4B (~52 GB weights) defaults to TP2 so one engine spans its
# 2-GPU slice with ample KV cache; smaller teachers default to TP1 (DP across the slice).
case "${RUN_KEY}" in
  26b-a4b-*) TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}" ;;
  *)         TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}" ;;
esac
MAX_WORKER_ATTEMPTS="${MAX_WORKER_ATTEMPTS:-5}"
# Separate local root per trace version: the generator refuses to write into a directory
# holding a different generation configuration, so v2 must not share v1's local dirs
# (their stale v1 run_config.json would block every spec that ran under v1).
# Trace family: RL-teacher study bundles vs the E4B-base (pre-training control) bundles.
case "${TRACE_SPEC}" in
  e4b-base-*) TRACE_LOCAL_BASE="${TRACE_LOCAL_BASE:-/tmp/gemma4_e4b_base_traces_v1}"; TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/gemma4-e4b-base-traces-topk128-v1}" ;;
  12b-base-*) TRACE_LOCAL_BASE="${TRACE_LOCAL_BASE:-/tmp/gemma4_12b_base_traces_v1}"; TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/gemma4-12b-base-traces-topk128-v1}" ;;
  q0p6b-base-*) TRACE_LOCAL_BASE="${TRACE_LOCAL_BASE:-/tmp/qwen3_0p6b_base_traces_v1}"; TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-0p6b-base-traces-topk128-v1}" ;;
  q4b-base-*|q1p7b-base-*) TRACE_LOCAL_BASE="${TRACE_LOCAL_BASE:-/tmp/qwen3_4b_base_traces_v1}"; TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-4b-base-traces-topk128-v1}" ;;
  q30bm-*|q30bh-*) TRACE_LOCAL_BASE="${TRACE_LOCAL_BASE:-/tmp/qwen3_30b_rl_traces_v1}"; TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-30b-rl-traces-topk128-v1}" ;;
  q4bv2*)          TRACE_LOCAL_BASE="${TRACE_LOCAL_BASE:-/tmp/qwen3_4b_rl_traces_v2data}"; TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-4b-rl-traces-topk128-v2data}" ;;
  q4bm-*|q4bh-*)   TRACE_LOCAL_BASE="${TRACE_LOCAL_BASE:-/tmp/qwen3_4b_rl_traces_v1}"; TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-4b-rl-traces-topk128-v1}" ;;
  *)          TRACE_LOCAL_BASE="${TRACE_LOCAL_BASE:-/tmp/gemma4_bestckpt_traces_v2}";  TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/gemma4-bestckpt-traces-topk128-v2}" ;;
esac
OUTPUT_ROOT="${OUTPUT_ROOT:-${TRACE_LOCAL_BASE}/${TRACE_SPEC}}"
# v2: v1 was generated through a text-only architecture override that corrupted the
# top-k logprobs and leaked <image|> into ~70% of responses; v1 must not be used.
TRACE_OUTPUT_S3_URI="${TRACE_OUTPUT_S3_URI:-${TRACE_S3_BASE}/${TRACE_SPEC}}"
TRACE_S3_MIRROR_ENABLE="${TRACE_S3_MIRROR_ENABLE:-true}"
DATA_DIR="${DATA_DIR:-${OUTPUT_ROOT}/source}"
TRAIN_DIR="${OUTPUT_ROOT}/train"
VALIDATION_DIR="${OUTPUT_ROOT}/validation"
mkdir -p "${DATA_DIR}" "${TRAIN_DIR}" "${VALIDATION_DIR}" "${OUTPUT_ROOT}/logs"

# validation-repeats 1 => the 300 unique validation questions (1 response each).
if [[ ${BAND} == all ]]; then
  # Union of the three bands (Qwen3-30B or Gemma 26B-PT): prep each band in a scratch dir, then write ONE train / val parquet under source/
  # (the training-view builder requires exactly one of each). Bands are disjoint by construction; checked here anyway.
  "${VENV}/bin/python" "${DATA_PREP_SCRIPT}" --data-dir "${OUTPUT_ROOT}/source_bands" --band easy --band medium --band hard --validation-repeats 1
  "${VENV}/bin/python" - "${OUTPUT_ROOT}/source_bands" "${DATA_DIR}" "${DATA_PREFIX}" <<'PY'
import sys
from pathlib import Path
import pandas as pd
src, dst, prefix = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
for split, suffix in (("train", "train"), ("val", "val300_x16")):
    parts = [pd.read_parquet(src / f"{prefix}_{band}_{suffix}.parquet") for band in ("easy", "medium", "hard")]
    uids = [set(p["uid"]) for p in parts]
    assert not (uids[0] & uids[1] or uids[0] & uids[2] or uids[1] & uids[2]), f"{split}: bands share uids"
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(dst / f"{prefix}_all_{suffix}.parquet", index=False)
    print(f"BAND_UNION {split}: {len(out)} rows, {out['uid'].nunique()} uids")
train = set(pd.read_parquet(dst / f"{prefix}_all_train.parquet")["uid"]); val = set(pd.read_parquet(dst / f"{prefix}_all_val300_x16.parquet")["uid"])
assert not train & val, "train / val share uids"
PY
else
  "${VENV}/bin/python" "${DATA_PREP_SCRIPT}" \
    --data-dir "${DATA_DIR}" --band "${BAND}" --validation-repeats 1
fi
TRAIN_PARQUET="${DATA_DIR}/${DATA_PREFIX}_${BAND}_train.parquet"
VALIDATION_PARQUET="${DATA_DIR}/${DATA_PREFIX}_${BAND}_${VALIDATION_FILE_SUFFIX:-val300_x16}.parquet"
if [[ ! -f ${TRAIN_PARQUET} || ! -f ${VALIDATION_PARQUET} ]]; then
  echo "FATAL: band source parquets missing (${TRAIN_PARQUET}, ${VALIDATION_PARQUET})" >&2
  exit 2
fi

count_unique_uids() {
  "${VENV}/bin/python" - "$1" <<'PY'
import sys
import pyarrow.parquet as pq
print(pq.read_table(sys.argv[1], columns=["uid"])["uid"].to_pandas().nunique())
PY
}
EXPECTED_TRAIN_QUESTIONS="$(count_unique_uids "${TRAIN_PARQUET}")"
EXPECTED_VALIDATION_QUESTIONS="$(count_unique_uids "${VALIDATION_PARQUET}")"
SOURCE_DATASET="${DIFFICULTY_DATASET_REPO}@${DIFFICULTY_DATASET_REVISION}:${BAND}-seed${GLOBAL_SEED}"

# TRACE_GPU_IDS pins this collection to explicit physical GPU indices (used by the
# async queue orchestrator, which does NOT set a parent CUDA_VISIBLE_DEVICES mask so
# each worker can re-select its absolute device). Falls back to CUDA_VISIBLE_DEVICES,
# then all visible GPUs.
if [[ -n ${TRACE_GPU_IDS:-} ]]; then
  IFS=',' read -r -a GPU_IDS <<< "${TRACE_GPU_IDS}"
elif [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
  IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
else
  mapfile -t GPU_IDS < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
fi
if ((${#GPU_IDS[@]} < 1)); then
  echo "FATAL: no visible GPU" >&2
  exit 2
fi
# TP consumes GPUs inside one engine; the rest are DP replicas (shard_id % NUM_WORKERS).
if (( ${#GPU_IDS[@]} % TENSOR_PARALLEL_SIZE != 0 )); then
  echo "FATAL: visible GPUs (${#GPU_IDS[@]}) not divisible by TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE}" >&2
  exit 2
fi
NUM_WORKERS=$(( ${#GPU_IDS[@]} / TENSOR_PARALLEL_SIZE ))
echo "TRACE_COLLECTION spec=${TRACE_SPEC} teacher_step=${BEST_STEP} gpus=${#GPU_IDS[@]} tp=${TENSOR_PARALLEL_SIZE} workers=${NUM_WORKERS} s3=${TRACE_OUTPUT_S3_URI}"

child_pids=()
cleanup_children() {
  local pid
  trap - INT TERM
  for pid in "${child_pids[@]:-}"; do
    kill -0 "${pid}" 2>/dev/null && kill "${pid}" 2>/dev/null || true
  done
  for pid in "${child_pids[@]:-}"; do wait "${pid}" 2>/dev/null || true; done
  exit 143
}
trap cleanup_children INT TERM

# One vLLM worker; DP shard = worker_id, pinned to its slice of GPUs.
run_worker() {
  local worker_id=$1 gpu_slice=$2 split=$3 samples=$4 input_parquet=$5 output_dir=$6 s3_subdir=$7
  local attempt status worker_pid log_path
  log_path="${OUTPUT_ROOT}/logs/${split}-worker-${worker_id}.log"
  worker_pid=

  terminate_worker() {
    trap - INT TERM
    if [[ -n ${worker_pid} ]] && kill -0 "${worker_pid}" 2>/dev/null; then
      kill -TERM -- "-${worker_pid}" 2>/dev/null || kill -TERM "${worker_pid}" 2>/dev/null || true
      wait "${worker_pid}" 2>/dev/null || true
    fi
    exit 143
  }
  trap terminate_worker INT TERM

  for ((attempt = 1; attempt <= MAX_WORKER_ATTEMPTS; attempt++)); do
    local generator_args=(
      rl-distill-scripts/data/generate_gemma4_distill_traces.py
      --teacher-model "${MODEL_DIR}"
      --teacher-content-sha256 "${TEACHER_CONTENT_SHA256}"
      --teacher-source-repo "${TEACHER_SOURCE_URI}"
      --teacher-source-revision "${TEACHER_CONTENT_SHA256}"
      --teacher-source-subfolder "${TEACHER_SOURCE_SUBFOLDER}"
      --input-parquet "${input_parquet}"
      --source-dataset "${SOURCE_DATASET}"
      --output-dir "${output_dir}"
      --direction "${DIRECTION}"
      --split "${split}"
      --chat-template "${CHAT_TEMPLATE}"
      --stop-strings "${STOP_STRINGS}"
      --stop-token-ids "${STOP_TOKEN_IDS}"
      "${VOCAB_ARGS[@]}"
      --samples-per-question "${samples}"
      --global-seed "${GLOBAL_SEED}"
      --temperature 1.0
      --top-p 1.0
      --sampling-top-k -1
      --max-prompt-tokens 4096
      --max-response-tokens 8192
      --max-model-len 12288
      --prompts-per-shard "${PROMPTS_PER_SHARD}"
      --row-group-rows "${ROW_GROUP_ROWS}"
      --worker-id "${worker_id}"
      --num-workers "${NUM_WORKERS}"
      --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
      --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
      --max-num-seqs "${MAX_NUM_SEQS}"
      --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
      # TRACE_MAX_SHARDS>0 = smoke run through the exact production path (default: all).
      --max-shards "${TRACE_MAX_SHARDS:--1}"
    )
    if [[ ${TRACE_S3_MIRROR_ENABLE,,} == true ]]; then
      generator_args+=(--s3-mirror-uri "${TRACE_OUTPUT_S3_URI}/${s3_subdir}")
    fi
    # TRACE_PIN_ENGINE_IDENTITY=1: resume an in-flight bundle after an engine-only change (TP size, batching) without
    # orphaning its shards -- both splits record the train split's engine/generator identity, actual values are logged
    # to engine_changes.jsonl (generate_gemma4_distill_traces.py --pin-engine-identity).
    if [[ ${TRACE_PIN_ENGINE_IDENTITY:-0} == 1 ]]; then
      generator_args+=(--pin-engine-identity "${TRAIN_DIR}/run_config.json")
    fi
    if [[ ${TRACE_STREAMING:-false} == true ]]; then
      generator_args+=(--streaming --raw-write-workers "${TRACE_RAW_WRITE_WORKERS:-4}"
        --raw-write-backlog "${TRACE_RAW_WRITE_BACKLOG:-32}")
    fi
    echo "[supervisor] split=${split} worker=${worker_id}/${NUM_WORKERS} gpus=${gpu_slice} attempt=${attempt}" | tee -a "${log_path}"
    # Per-worker compile caches: 8 TP-1 workers compiling into one shared vLLM/inductor/Triton cache raced at startup
    # (2026-10-09: 4 of 8 workers exited 2 during engine init; their retries on the same GPUs then ran fine).
    setsid env CUDA_VISIBLE_DEVICES="${gpu_slice}" PYTHONDONTWRITEBYTECODE=1 VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT}-w${worker_id}" \
      TORCHINDUCTOR_CACHE_DIR="/tmp/inductor-cache-w${worker_id}" TRITON_CACHE_DIR="/tmp/triton-cache-w${worker_id}" \
      "${VENV}/bin/python" "${generator_args[@]}" > >(tee -a "${log_path}" | _progress_to_pod_log "${worker_id}") 2>&1 &   # tok/s -> pod log
    worker_pid=$!
    # Capture wait's status directly: `status=$?` after `if wait ...; fi` reads the if
    # statement's own status (always 0), which hid every real exit code and defeated the
    # no-retry check below. Under `set -e` a bare failing `wait` aborts this subshell before
    # the retry loop runs (2026-09-14: transient vLLM startup failures were never retried), so
    # capture the status through `||`.
    status=0; wait "${worker_pid}" || status=$?
    if ((status == 0)); then
      worker_pid=; echo "[supervisor] split=${split} worker=${worker_id} complete" | tee -a "${log_path}"; return 0
    fi
    worker_pid=
    echo "[supervisor] split=${split} worker=${worker_id} failed status=${status}" | tee -a "${log_path}" >&2
    if ((status == 3)); then
      echo "[supervisor] deterministic validation failure; not retrying" | tee -a "${log_path}" >&2
      return "${status}"
    fi
    ((attempt < MAX_WORKER_ATTEMPTS)) && sleep 10
  done
  return 1
}

# Forward per-shard TRACE_SHARD_DONE lines and vLLM's live tqdm throughput ("est. speed ... output: N toks/s"; tqdm
# separates updates with \r) to the pod log, at most one progress line per worker per minute.
_progress_to_pod_log() {
  local worker=$1 last=-60 line
  { stdbuf -oL tr '\r' '\n' 2>/dev/null || tr '\r' '\n'; } | while IFS= read -r line; do
    case "${line}" in
      *TRACE_SHARD_DONE*|*TRACE_STREAM_*|*TRACE_RESTORE*|*pin-engine*) echo "${line}" ;;
      ERROR:*|*Traceback*|*Error:*|*": error:"*|*"out of memory"*) echo "[worker ${worker}] ${line}" ;;   # include argparse failures
      *"est. speed"*) if (( SECONDS - last >= 60 )); then echo "[progress] worker=${worker} ${line##*|}"; last=${SECONDS}; fi ;;
    esac
  done
}

# Launch NUM_WORKERS DP workers for one split, each owning TENSOR_PARALLEL_SIZE GPUs.
run_split() {
  local split=$1 samples=$2 input_parquet=$3 output_dir=$4 s3_subdir=$5
  local worker_id gpu_slice status=0
  child_pids=()
  for ((worker_id = 0; worker_id < NUM_WORKERS; worker_id++)); do
    gpu_slice="$(IFS=,; echo "${GPU_IDS[*]:worker_id*TENSOR_PARALLEL_SIZE:TENSOR_PARALLEL_SIZE}")"
    run_worker "${worker_id}" "${gpu_slice}" "${split}" "${samples}" "${input_parquet}" "${output_dir}" "${s3_subdir}" &
    child_pids+=("$!")
    (( worker_id + 1 < NUM_WORKERS )) && sleep "${TRACE_WORKER_STAGGER_S:-20}"   # stagger engine init (startup race above)
  done
  for pid in "${child_pids[@]}"; do wait "${pid}" || status=1; done
  child_pids=()
  if ((status != 0)); then echo "FATAL: ${split} trace worker failed" >&2; exit 1; fi
}

run_split train      "${TRAIN_SAMPLES_PER_QUESTION}"      "${TRAIN_PARQUET}"      "${TRAIN_DIR}"      train
run_split validation "${VALIDATION_SAMPLES_PER_QUESTION}" "${VALIDATION_PARQUET}" "${VALIDATION_DIR}" validation

# Grading, rank/schema validation and parquet conversion start only after BOTH
# splits have finished generation and their ungraded responses are durable.
if [[ ${TRACE_STREAMING:-false} == true ]]; then
  for split in train validation; do
    finalize_args=(--root "${OUTPUT_ROOT}/${split}" --tokenizer-model "${MODEL_DIR}"
      --workers "${TRACE_FINALIZE_WORKERS:-8}")
    if [[ ${TRACE_S3_MIRROR_ENABLE,,} == true ]]; then
      finalize_args+=(--s3-mirror-uri "${TRACE_OUTPUT_S3_URI}/${split}")
    fi
    "${VENV}/bin/python" rl-distill-scripts/data/stream_gemma4_distill_traces.py "${finalize_args[@]}" \
      2>&1 | tee "${OUTPUT_ROOT}/logs/finalize-${split}.log"
  done
fi

"${VENV}/bin/python" rl-distill-scripts/data/validate_gemma4_distill_traces.py \
  --workers "${TRACE_VALIDATION_WORKERS:-16}" \
  --split-dir "train=${TRAIN_DIR}" \
  --split-dir "validation=${VALIDATION_DIR}" \
  --output-index "${OUTPUT_ROOT}/dataset_index.json" \
  --tokenizer-model "${MODEL_DIR}" \
  --local-files-only \
  --expected-train-questions "${EXPECTED_TRAIN_QUESTIONS}" \
  --expected-validation-questions "${EXPECTED_VALIDATION_QUESTIONS}" \
  --expected-train-samples-per-question "${TRAIN_SAMPLES_PER_QUESTION}" \
  --expected-validation-samples-per-question "${VALIDATION_SAMPLES_PER_QUESTION}" \
  2>&1 | tee "${OUTPUT_ROOT}/logs/final-validation.log"

"${VENV}/bin/python" - "${OUTPUT_ROOT}/dataset_index.json" "${TRACE_SPEC}" "${TRACE_OUTPUT_S3_URI}" <<'PY'
import json, sys
from datetime import UTC, datetime
from pathlib import Path

index_path = Path(sys.argv[1])
index = json.loads(index_path.read_text(encoding="utf-8"))
Path(index_path.with_name("COMPLETE.json")).write_text(
    json.dumps(
        {
            "schema_version": 1,
            "trace_spec": sys.argv[2],
            "s3_uri": sys.argv[3],
            "completed_at": datetime.now(UTC).isoformat(),
            "dataset_index_sha256": index["dataset_index_sha256"],
            "total_rows": index["total_rows"],
            "total_response_tokens": index["total_response_tokens"],
        },
        indent=2,
        sort_keys=True,
    )
    + "\n"
)
PY

if [[ ${TRACE_S3_MIRROR_ENABLE,,} == true ]]; then
  "${VENV}/bin/python" rl-distill-scripts/data/gemma4_trace_s3.py upload \
    --s3-uri "${TRACE_OUTPUT_S3_URI}" \
    --root "${OUTPUT_ROOT}" \
    "${TRAIN_PARQUET}" \
    "${VALIDATION_PARQUET}" \
    "${OUTPUT_ROOT}/dataset_index.json" \
    "${OUTPUT_ROOT}/logs/final-validation.log" \
    "${OUTPUT_ROOT}/COMPLETE.json"
else
  echo "TRACE_S3_MIRROR_DISABLED output=${OUTPUT_ROOT}"
fi

echo "TRACE_COLLECTION_COMPLETE spec=${TRACE_SPEC} s3=${TRACE_OUTPUT_S3_URI}"
}

main "$@"
