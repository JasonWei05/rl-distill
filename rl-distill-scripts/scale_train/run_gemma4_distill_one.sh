#!/usr/bin/env bash
# One off-policy top-128 forward-KL distillation run: TEACHER_SPEC's v2 traces -> STUDENT base.
#
#   TEACHER_SPEC=12b-easy STUDENT=e4b DISTILL_GPU_IDS=0,1,2,3 bash run_gemma4_distill_one.sh
#
# Pipeline (all steps idempotent / cached under /tmp):
#   1. locate the teacher's COMPLETE trace bundle (local trace root, else the HF dataset repo, else S3)
#   2. build the derived training view (build_gemma4_distill_training_view.py)
#   3. snapshot the student base model; compute the teacher/student identity SHAs the
#      audited launcher pins
#   4. exec gemma4_topk_distill_fsdp2.sh with the study's recipe: global batch 64, 500 steps
#      (epochs capped at 100 so steps bind), lr 2.5e-6, 100 warmup, linear decay to 2.5e-7,
#      singleton micro-batches under the audited 4096 padded-token ceiling
#
# Students: e4b -> google/gemma-4-E4B (4 GPUs), e2b -> google/gemma-4-E2B (2 GPUs): fp32 master +
# Adam state does not fit e2b on one GPU or e4b on two alongside the activations. On 2 GPUs the e2b
# runs use a 2048-token vocab-KL chunk: with 4096 the 12b-medium traces ran the pair to 81.1/81.5 GB
# and the cuDNN attention backward failed (2026-09-04); the chunk only changes memory, not the
# objective. The runner refuses smaller layouts than these. A teacher's
# trace set is reused for both students; the recorded direction label is passed through and
# the student is verified by identity SHA (see preflight_gemma4_distill_training_view.py).

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

TEACHER_SPEC="${TEACHER_SPEC:?e.g. 12b-easy (any trace spec of run_gemma4_bestckpt_trace_collection.sh)}"
STUDENT="${STUDENT:?e4b, e2b, 12b, 26b, q30b, q4b or q1p7b}"
DISTILL_GPU_IDS="${DISTILL_GPU_IDS:?comma-separated physical GPU indices for this run}"
IFS=',' read -r -a GPU_IDS <<< "${DISTILL_GPU_IDS}"

case "${STUDENT}" in
  e4b) STUDENT_REPO=google/gemma-4-E4B; STUDENT_REVISION_DEFAULT=411aa17b749aa952df1359d2dcea73917a544d9a; STUDENT_MIN_GPUS=4; KL_CHUNK_DEFAULT=4096 ;;
  e2b) STUDENT_REPO=google/gemma-4-E2B; STUDENT_REVISION_DEFAULT=d29ff6b45f081a49ee2733a859c9c9c2d95d1a6f; STUDENT_MIN_GPUS=2; KL_CHUNK_DEFAULT=2048 ;;
  # Larger students for the pre-training control (E4B base traces -> 12B / 26B-A4B). fp32 master + Adam need
  # all 8 H100s; 12B uses the unified decoder layer class, 26B-A4B (MoE experts live inside the text layer) the text one.
  12b) STUDENT_REPO=google/gemma-4-12B;     STUDENT_REVISION_DEFAULT=023679ed352de9bb66cc873c9009ce3482585c08; STUDENT_MIN_GPUS=8; KL_CHUNK_DEFAULT=2048 ;;
  26b) STUDENT_REPO=google/gemma-4-26B-A4B; STUDENT_REVISION_DEFAULT=24548b62aa021d562695c04aaf7758a1ea47990b; STUDENT_MIN_GPUS=8; KL_CHUNK_DEFAULT=1024 ;;
  # Qwen3-4B-Base traces -> Qwen3-30B-A3B-Base (same tokenizer). 30.5B params x 16 B (fp32 master + grad + Adam) = 61 GB/GPU on 8.
  q30b) STUDENT_REPO=Qwen/Qwen3-30B-A3B-Base; STUDENT_REVISION_DEFAULT=1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9; STUDENT_MIN_GPUS=8; KL_CHUNK_DEFAULT=1024 ;;
  # Qwen3-4B-Base student (RL'd Qwen3-30B-A3B teacher traces): dense, tied embeddings, 4 GPUs as for e4b.
  q4b)  STUDENT_REPO=Qwen/Qwen3-4B-Base;      STUDENT_REVISION_DEFAULT=906bfd4b4dc7f14ee4320094d8b41684abff8539; STUDENT_MIN_GPUS=4; KL_CHUNK_DEFAULT=4096 ;;
  # Qwen3-1.7B-Base student (same RL'd 30B traces): dense, tied; fp32 master + grad + Adam of 2.0B params = 16 GB/GPU on 2.
  q1p7b) STUDENT_REPO=Qwen/Qwen3-1.7B-Base;   STUDENT_REVISION_DEFAULT=ea980cb0a6c2ae4b936e82123acc929f1cec04c1; STUDENT_MIN_GPUS=2; KL_CHUNK_DEFAULT=4096 ;;
  *) echo "FATAL: STUDENT must be e4b, e2b, 12b, 26b, q30b, q4b or q1p7b, got ${STUDENT}" >&2; exit 2 ;;
esac
case "${STUDENT}" in
  12b)  export FSDP_TRANSFORMER_LAYER_CLS_TO_WRAP="${FSDP_TRANSFORMER_LAYER_CLS_TO_WRAP:-Gemma4UnifiedTextDecoderLayer}" ;;
  # untied embeddings: the per-rank local load (VERL_FSDP2_LOCAL_LOAD=1) supports tied models only (as in the Qwen RL runs)
  # untied: embed/lm_head stay in the root FSDP unit (the chunked-LM-head loss deadlocks when lm_head is its own unit)
  q30b) export FSDP_TRANSFORMER_LAYER_CLS_TO_WRAP="${FSDP_TRANSFORMER_LAYER_CLS_TO_WRAP:-Qwen3MoeDecoderLayer}" VERL_FSDP2_LOCAL_LOAD="${VERL_FSDP2_LOCAL_LOAD:-0}" VERL_FSDP2_WRAP_EMBED_LM_HEAD=0 ;;
  q4b|q1p7b) export FSDP_TRANSFORMER_LAYER_CLS_TO_WRAP="${FSDP_TRANSFORMER_LAYER_CLS_TO_WRAP:-Qwen3DecoderLayer}" ;;
  *)    export FSDP_TRANSFORMER_LAYER_CLS_TO_WRAP="${FSDP_TRANSFORMER_LAYER_CLS_TO_WRAP:-Gemma4TextDecoderLayer}" ;;
esac
if (( ${#GPU_IDS[@]} < STUDENT_MIN_GPUS )) && [[ ${ALLOW_UNDERSIZED_STUDENT_LAYOUT:-false} != true ]]; then
  echo "FATAL: ${STUDENT} student needs >= ${STUDENT_MIN_GPUS} GPUs (got ${#GPU_IDS[@]}: ${DISTILL_GPU_IDS}); set ALLOW_UNDERSIZED_STUDENT_LAYOUT=true to override" >&2
  exit 2
fi
# Pinned to the base models' immutable commits (`main` on 2026-09-04) so every run shares one student
# identity; override STUDENT_REVISION deliberately.
STUDENT_REVISION="${STUDENT_REVISION:-${STUDENT_REVISION_DEFAULT}}"

# Trace family follows the spec: RL-teacher study bundles (bestckpt v2) or the E4B-base control bundles
# (run_gemma4_bestckpt_trace_collection.sh e4b-base-* specs: 16 train samples, own local/S3 prefix, no HF dataset mirror).
case "${TEACHER_SPEC}" in
  e4b-base-*)
    TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/gemma4-e4b-base-traces-topk128-v1}"
    TRACE_LOCAL_ROOT="${TRACE_LOCAL_ROOT:-/tmp/gemma4_e4b_base_traces_v1/${TEACHER_SPEC}}"
    TRACE_HF_DATASET_BASE="${TRACE_HF_DATASET_BASE-}"
    TRAIN_SAMPLES_PER_QUESTION="${TRAIN_SAMPLES_PER_QUESTION:-16}"
    PROJECT_NAME="${PROJECT_NAME:-gemma4-e4b-base-distill-v1}"
    ;;
  12b-base-*)
    # Untrained Gemma 4 12B base teacher (run_gemma4_bestckpt_trace_collection.sh 12b-base-all): band-union bundle, 8 train samples
    # (set by the caller), S3 only.
    TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/gemma4-12b-base-traces-topk128-v1}"
    TRACE_LOCAL_ROOT="${TRACE_LOCAL_ROOT:-/tmp/gemma4_12b_base_traces_v1/${TEACHER_SPEC}}"
    TRACE_HF_DATASET_BASE="${TRACE_HF_DATASET_BASE-}"
    TRAIN_SAMPLES_PER_QUESTION="${TRAIN_SAMPLES_PER_QUESTION:-8}"
    PROJECT_NAME="${PROJECT_NAME:-gemma4-12b-base-distill-v1}"
    ;;
  q0p6b-base-*)
    TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-0p6b-base-traces-topk128-v1}"
    TRACE_LOCAL_ROOT="${TRACE_LOCAL_ROOT:-/tmp/qwen3_0p6b_base_traces_v1/${TEACHER_SPEC}}"
    TRACE_HF_DATASET_BASE="${TRACE_HF_DATASET_BASE-}"
    TRAIN_SAMPLES_PER_QUESTION="${TRAIN_SAMPLES_PER_QUESTION:-8}"
    PROJECT_NAME="${PROJECT_NAME:-qwen3-0p6b-base-distill-v1}"
    ;;
  q4b-base-*|q1p7b-base-*)
    # Untrained Qwen3-4B-Base / Qwen3-1.7B-Base teacher (run_gemma4_bestckpt_trace_collection.sh q4b-base-* / q1p7b-base-* specs):
    # 16 train samples (the band-union *-all bundles: 8, set by the caller), S3 only.
    TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-4b-base-traces-topk128-v1}"
    TRACE_LOCAL_ROOT="${TRACE_LOCAL_ROOT:-/tmp/qwen3_4b_base_traces_v1/${TEACHER_SPEC}}"
    TRACE_HF_DATASET_BASE="${TRACE_HF_DATASET_BASE-}"
    TRAIN_SAMPLES_PER_QUESTION="${TRAIN_SAMPLES_PER_QUESTION:-16}"
    PROJECT_NAME="${PROJECT_NAME:-qwen3-4b-base-distill-v1}"
    ;;
  q30bm-*|q30bh-*|q30bvh-*)
    # Qwen3-30B-A3B medium / hard / very_hard RL teacher (run_gemma4_bestckpt_trace_collection.sh q30bm-* specs): 16 train samples, S3 only.
    TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-30b-rl-traces-topk128-v1}"
    TRACE_LOCAL_ROOT="${TRACE_LOCAL_ROOT:-/tmp/qwen3_30b_rl_traces_v1/${TEACHER_SPEC}}"
    TRACE_HF_DATASET_BASE="${TRACE_HF_DATASET_BASE-}"
    TRAIN_SAMPLES_PER_QUESTION="${TRAIN_SAMPLES_PER_QUESTION:-16}"
    PROJECT_NAME="${PROJECT_NAME:-qwen3-30b-rl-distill-v1}"
    ;;
  q4bv2*)
    # Qwen3-4B v2-data IcePop RL teacher (run_gemma4_bestckpt_trace_collection.sh q4bv2* specs): S3 only.
    TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-4b-rl-traces-topk128-v2data}"
    TRACE_LOCAL_ROOT="${TRACE_LOCAL_ROOT:-/tmp/qwen3_4b_rl_traces_v2data/${TEACHER_SPEC}}"
    TRACE_HF_DATASET_BASE="${TRACE_HF_DATASET_BASE-}"
    TRAIN_SAMPLES_PER_QUESTION="${TRAIN_SAMPLES_PER_QUESTION:-1}"
    PROJECT_NAME="${PROJECT_NAME:-qwen3-4b-rl-distill-v2data}"
    ;;
  q4bm-*|q4bh-*|q4bvh-*)
    # Qwen3-4B-Base medium / hard / very_hard RL teacher (run_gemma4_bestckpt_trace_collection.sh q4bm-* specs): 16 train samples, S3 only.
    TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/qwen3-4b-rl-traces-topk128-v1}"
    TRACE_LOCAL_ROOT="${TRACE_LOCAL_ROOT:-/tmp/qwen3_4b_rl_traces_v1/${TEACHER_SPEC}}"
    TRACE_HF_DATASET_BASE="${TRACE_HF_DATASET_BASE-}"
    TRAIN_SAMPLES_PER_QUESTION="${TRAIN_SAMPLES_PER_QUESTION:-16}"
    PROJECT_NAME="${PROJECT_NAME:-qwen3-4b-rl-distill-v1}"
    ;;
  12bd-*|12br-*|12bo-*|26bd-*|26bw-*)
    # RL-on-distilled 12B teacher (§9.0 step 190): bestckpt-v2 trace family on S3, 16 train samples (§9 recipe), no HF dataset mirror.
    TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/gemma4-bestckpt-traces-topk128-v2}"
    TRACE_LOCAL_ROOT="${TRACE_LOCAL_ROOT:-/tmp/gemma4_bestckpt_traces_v2/${TEACHER_SPEC}}"
    TRAIN_SAMPLES_PER_QUESTION="${TRAIN_SAMPLES_PER_QUESTION:-16}"
    TRACE_HF_DATASET_BASE="${TRACE_HF_DATASET_BASE-}"
    case "${TEACHER_SPEC}" in 12br-*) PROJECT_NAME="${PROJECT_NAME:-gemma4-12br-distill-v1}" ;; 12bo-*) PROJECT_NAME="${PROJECT_NAME:-gemma4-12bo-distill-v1}" ;; 26bd-*) PROJECT_NAME="${PROJECT_NAME:-gemma4-26bd-distill-v1}" ;; 26bw-*) PROJECT_NAME="${PROJECT_NAME:-gemma4-26bw-distill-v1}" ;; *) PROJECT_NAME="${PROJECT_NAME:-gemma4-12bd-distill-v1}" ;; esac
    ;;
  *)
    TRACE_S3_BASE="${TRACE_S3_BASE:-s3://scale-ml/genai/rl-distill/gemma4-bestckpt-traces-topk128-v2}"
    TRACE_LOCAL_ROOT="${TRACE_LOCAL_ROOT:-/tmp/gemma4_bestckpt_traces_v2/${TEACHER_SPEC}}"
    ;;
esac
VIEW_S3_BASE="${VIEW_S3_BASE:-s3://scale-ml/genai/rl-distill/gemma4-distill-views-v2}"
SOURCE_ROOT="${SOURCE_ROOT:-/tmp/gemma4_distill_sources/${TEACHER_SPEC}}"
STUDENTS_ROOT="${STUDENTS_ROOT:-/tmp/gemma4_distill_students}"

# Band trace bundles: 3000 train questions x 8 samples + 300 validation questions x 1 sample.
# Default view: train on ALL 3000 x 8 = 24,000 rows; validate every TEST_FREQ steps on 128 of the
# teacher's own validation-split generations (VALIDATION_SOURCE=validation). VALIDATION_SOURCE=train
# restores the old behavior of carving validation questions out of the train roster.
SOURCE_QUESTIONS="${SOURCE_QUESTIONS:-3000}"
VALIDATION_SOURCE="${VALIDATION_SOURCE:-validation}"
TRAIN_QUESTIONS="${TRAIN_QUESTIONS:-3000}"
VALIDATION_QUESTIONS="${VALIDATION_QUESTIONS:-128}"
TRAIN_SAMPLES_PER_QUESTION="${TRAIN_SAMPLES_PER_QUESTION:-8}"
VALIDATION_SAMPLE_INDEX="${VALIDATION_SAMPLE_INDEX:-0}"
VIEW_SEED="${VIEW_SEED:-42}"
# One cached view per selection: the view is reused only when every selection knob matches, so a
# changed VALIDATION_SOURCE or question count can never silently train on a stale view.
VIEW_TAG="train${TRAIN_QUESTIONS}x${TRAIN_SAMPLES_PER_QUESTION}-val-${VALIDATION_SOURCE}${VALIDATION_QUESTIONS}-s${VALIDATION_SAMPLE_INDEX}-seed${VIEW_SEED}"
VIEW_ROOT="${VIEW_ROOT:-/tmp/gemma4_distill_views/${TEACHER_SPEC}/${VIEW_TAG}}"

export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-west-2}"
export AWS_REGION="${AWS_REGION:-us-west-2}"
if [[ -z "${AWS_PROFILE:-}" ]] && aws configure list-profiles 2>/dev/null | grep -qx ml-worker; then
  export AWS_PROFILE=ml-worker
fi
if [[ -f .env ]]; then set -a; source .env; set +a; fi

export VENV="${VENV:-/tmp/.venv-gemma4}"
if [[ ! -x ${VENV}/bin/python ]]; then
  echo "FATAL: VENV=${VENV} has no python; build it with rl-distill-scripts/setup_env_gemma4.sh" >&2
  exit 2
fi
PY="${VENV}/bin/python"
export HF_HOME="${HF_HOME:-/tmp/hf_cache}"

echo "DISTILL_ONE teacher=${TEACHER_SPEC} student=${STUDENT} gpus=${DISTILL_GPU_IDS} nproc=${#GPU_IDS[@]}"

# --- 1. teacher trace bundle -----------------------------------------------------------------
# Resolution order: local bundle -> HF dataset repo (${TRACE_HF_DATASET_BASE}-<spec>, the layout
# data/upload_gemma4_trace_bundle_hf.py produces) -> S3 mirror. The HF download lands in the local
# root so later runs on this node take the local branch. TRACE_HF_DATASET_BASE="" disables the HF step.
TRACE_HF_DATASET_BASE="${TRACE_HF_DATASET_BASE-JWei05/gemma4-bestckpt-traces-topk128-v2}"
TRACE_HF_REVISION="${TRACE_HF_REVISION:-main}"
if [[ ! -f ${TRACE_LOCAL_ROOT}/dataset_index.json && -n ${TRACE_HF_DATASET_BASE} ]]; then
  echo "DISTILL_ONE bundle=hf hf://datasets/${TRACE_HF_DATASET_BASE}-${TEACHER_SPEC}@${TRACE_HF_REVISION} -> ${TRACE_LOCAL_ROOT}"
  "${PY}" - "${TRACE_HF_DATASET_BASE}-${TEACHER_SPEC}" "${TRACE_HF_REVISION}" "${TRACE_LOCAL_ROOT}" "${TEACHER_SPEC}" <<'PY'
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.utils import RepositoryNotFoundError

repo, revision, local_root, spec = sys.argv[1:5]
try:
    snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=local_root,
                      ignore_patterns=[".gitattributes", "README.md"])
except RepositoryNotFoundError:
    print(f"DISTILL_ONE bundle=hf-missing {repo} (falling through to S3)")
    sys.exit(0)
root = Path(local_root)
index_path = root / "dataset_index.json"
if not index_path.exists():
    raise SystemExit(f"FATAL: {repo} has no dataset_index.json; it is not a validated trace bundle")
if not (root / "COMPLETE.json").exists():
    # dataset_index.json is only written by a successful final validation, so it is equivalent
    # evidence of completion; older uploads omitted the marker.
    index = json.loads(index_path.read_text(encoding="utf-8"))
    (root / "COMPLETE.json").write_text(json.dumps({
        "schema_version": 1, "trace_spec": spec, "s3_uri": f"hf://datasets/{repo}@{revision}",
        "completed_at": datetime.now(UTC).isoformat(), "dataset_index_sha256": index["dataset_index_sha256"],
        "total_rows": index["total_rows"], "total_response_tokens": index["total_response_tokens"],
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"DISTILL_ONE bundle=hf wrote COMPLETE.json from dataset_index.json ({index['total_rows']} rows)")
PY
fi

if [[ -f ${TRACE_LOCAL_ROOT}/dataset_index.json && -f ${TRACE_LOCAL_ROOT}/COMPLETE.json ]]; then
  SOURCE_ROOT="${TRACE_LOCAL_ROOT}"
  echo "DISTILL_ONE bundle=local ${SOURCE_ROOT}"
else
  if ! aws s3 ls "${TRACE_S3_BASE}/${TEACHER_SPEC}/COMPLETE.json" >/dev/null 2>&1; then
    echo "FATAL: ${TEACHER_SPEC} trace bundle is not complete (no COMPLETE.json at ${TRACE_S3_BASE}/${TEACHER_SPEC})" >&2
    exit 3
  fi
  mkdir -p "${SOURCE_ROOT}"
  echo "DISTILL_ONE bundle=s3 ${TRACE_S3_BASE}/${TEACHER_SPEC} -> ${SOURCE_ROOT}"
  aws s3 sync --only-show-errors "${TRACE_S3_BASE}/${TEACHER_SPEC}" "${SOURCE_ROOT}"
fi
if ! compgen -G "${SOURCE_ROOT}/source/*.parquet" >/dev/null; then
  echo "FATAL: the view builder needs the bundle's source/ roster parquet; ${SOURCE_ROOT}/source/ has none." >&2
  echo "       Re-upload the bundle with data/upload_gemma4_trace_bundle_hf.py (it includes source/), or copy" >&2
  echo "       source/ from the node that generated the traces." >&2
  exit 3
fi

# --- 2. derived training view ----------------------------------------------------------------
if [[ -f ${VIEW_ROOT}/dataset_index.json ]]; then
  # A view left behind by another builder version fails deep inside the launcher; say so up front instead.
  (cd rl-distill-scripts/data && "${PY}" - "${VIEW_ROOT}/dataset_index.json" <<'PY'
import json
import sys

from build_gemma4_distill_training_view import VIEW_SCHEMA_VERSION

path = sys.argv[1]
found = json.load(open(path)).get("schema_version")
if found != VIEW_SCHEMA_VERSION:
    raise SystemExit(f"FATAL: cached view {path} has schema {found!r}, builder writes {VIEW_SCHEMA_VERSION!r}; remove that view directory (or set VIEW_ROOT) and rerun")
PY
  )
  echo "DISTILL_ONE view=cached ${VIEW_ROOT}"
else
  echo "DISTILL_ONE view=build ${VIEW_ROOT}"
  # --source-s3-uri is provenance metadata recorded in the view (no S3 access needed); the
  # view is only uploaded when DISTILL_S3_ENABLE=true (default) — set false on nodes without
  # scale-ml S3 write access to run fully locally.
  view_s3_args=()
  if [[ ${DISTILL_S3_ENABLE:-true} == true ]]; then view_s3_args=(--output-s3-uri "${VIEW_S3_BASE}/${TEACHER_SPEC}"); fi
  "${PY}" rl-distill-scripts/data/build_gemma4_distill_training_view.py \
    --source-root "${SOURCE_ROOT}" \
    --output-root "${VIEW_ROOT}" \
    --source-s3-uri "${TRACE_S3_BASE}/${TEACHER_SPEC}" \
    "${view_s3_args[@]}" \
    --seed "${VIEW_SEED}" \
    --train-questions "${TRAIN_QUESTIONS}" \
    --validation-questions "${VALIDATION_QUESTIONS}" \
    --train-samples-per-question "${TRAIN_SAMPLES_PER_QUESTION}" \
    --validation-sample-index "${VALIDATION_SAMPLE_INDEX}" \
    --validation-source "${VALIDATION_SOURCE}" \
    --expected-source-questions "${SOURCE_QUESTIONS}" \
    --expected-source-samples-per-question "${TRAIN_SAMPLES_PER_QUESTION}"
fi

# --- 3. student snapshot + pinned identities -------------------------------------------------
mkdir -p "${STUDENTS_ROOT}"
IDENTITY_JSON="$(cd rl-distill-scripts/data && "${PY}" - "${STUDENT_REPO}" "${STUDENT_REVISION}" "${STUDENTS_ROOT}" "${VIEW_ROOT}/dataset_index.json" <<'PY'
import json, sys
from pathlib import Path

from huggingface_hub import snapshot_download

import preflight_gemma4_topk_distill as source_preflight
from gemma4_distill_trace_schema import hash_json

repo, revision, students_root, view_index_path = sys.argv[1:5]
snap = Path(snapshot_download(repo, revision=revision))  # HF cache path ends in snapshots/<commit>
commit = snap.name
model_dir = Path(students_root) / f"{repo.split('/')[-1]}-{commit}"
if not model_dir.exists():
    import shutil
    shutil.copytree(snap, model_dir, symlinks=False)

view = json.loads(Path(view_index_path).read_text())
teacher = view.get("teacher")
if not isinstance(teacher, dict):
    teacher = (view.get("generation") or {}).get("teacher")
if not isinstance(teacher, dict):
    raise SystemExit("view dataset_index has no teacher identity block")
# Emit shell assignments (no jq dependency on the node).
print(f"MODEL_PATH={model_dir}")
print(f"STUDENT_COMMIT={commit}")
print(f"EXPECTED_TEACHER_IDENTITY_SHA256={hash_json(teacher)}")
print(f"EXPECTED_STUDENT_IDENTITY_SHA256={source_preflight._student_identity_sha256(str(model_dir), None)}")
print(f"DISTILL_DIRECTION={view['direction']}")
PY
)"
eval "${IDENTITY_JSON}"
echo "DISTILL_ONE student_snapshot=${MODEL_PATH} (${STUDENT_REPO}@${STUDENT_COMMIT})"
echo "DISTILL_ONE direction=${DISTILL_DIRECTION} teacher_identity=${EXPECTED_TEACHER_IDENTITY_SHA256} student_identity=${EXPECTED_STUDENT_IDENTITY_SHA256}"

# --- 4. launch --------------------------------------------------------------------------------
export MODEL_PATH DISTILL_DIRECTION EXPECTED_TEACHER_IDENTITY_SHA256 EXPECTED_STUDENT_IDENTITY_SHA256
export DATASET_INDEX="${VIEW_ROOT}/dataset_index.json"
export EXPECTED_TRAIN_QUESTIONS="${TRAIN_QUESTIONS}"
export EXPECTED_VALIDATION_QUESTIONS="${VALIDATION_QUESTIONS}"
export EXPECTED_TRAIN_SAMPLES_PER_QUESTION="${TRAIN_SAMPLES_PER_QUESTION}"
export EXPECTED_VALIDATION_SAMPLES_PER_QUESTION=1
export NPROC_PER_NODE="${#GPU_IDS[@]}"
export CUDA_VISIBLE_DEVICES="${DISTILL_GPU_IDS}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
# Micro-batching as in the audited production distillation: one sequence per micro-batch, padded-token
# ceiling 4096 (long samples go alone), KL over 4096-token vocab chunks. Global batch 64 -> 32 micro-steps
# per GPU on the 2-GPU e2b runs, 16 on the 4-GPU e4b runs.
export MICRO_BATCH_SIZE_PER_GPU="${MICRO_BATCH_SIZE_PER_GPU:-1}"
export MAX_PADDED_TOKENS_PER_MICROBATCH="${MAX_PADDED_TOKENS_PER_MICROBATCH:-4096}"
export FULL_VOCAB_KL_CHUNK_SIZE="${FULL_VOCAB_KL_CHUNK_SIZE:-${KL_CHUNK_DEFAULT}}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-500}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-100}"
export LR="${LR:-2.5e-6}"
export LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-100}"
export LR_SCHEDULER_TYPE="${LR_SCHEDULER_TYPE:-linear}"
export MIN_LR_RATIO="${MIN_LR_RATIO:-0.1}"   # 2.5e-6 * 0.1 = 2.5e-7 final LR
export PROJECT_NAME="${PROJECT_NAME:-gemma4-bestckpt-distill-v2}"
# The run name carries the peak LR and GPU count so a redo at another LR gets its own W&B run.
export EXP_NAME="${EXP_NAME:-${TEACHER_SPEC}-to-${STUDENT}-base-bs${TRAIN_BATCH_SIZE}-s${TOTAL_TRAINING_STEPS}-lr${LR}-g${#GPU_IDS[@]}}"
# Logging: console + wandb (project PROJECT_NAME); validation KL on the held-out rows every TEST_FREQ steps.
export TRAIN_LOGGER="${TRAIN_LOGGER:-[\"console\",\"wandb\"]}"
if [[ ${TRAIN_LOGGER} == *wandb* && -z ${WANDB_API_KEY:-} ]]; then
  echo "FATAL: TRAIN_LOGGER includes wandb but WANDB_API_KEY is not set (add it to .env)" >&2
  exit 2
fi
export TEST_FREQ="${TEST_FREQ:-10}"
# Checkpoints: no periodic local saves (SAVE_FREQ=0 -> the trainer saves only at the final step), the
# final save contains just the HF export (no FSDP/Adam shards), it is pushed to the Hub as
# <HF_PUSH_REPO>/step_<N>/ and the local copy is deleted after a successful upload.
export SAVE_FREQ="${SAVE_FREQ:-0}"
export CHECKPOINT_SAVE_CONTENTS="${CHECKPOINT_SAVE_CONTENTS:-[\"hf_model\"]}"
export HF_PUSH_ENABLE="${HF_PUSH_ENABLE:-true}"
export HF_PUSH_REPO="${HF_PUSH_REPO:-JWei05/Distill-gemma4-${TEACHER_SPEC}-to-${STUDENT}-base}"
export HF_PUSH_PRIVATE="${HF_PUSH_PRIVATE:-false}"
export HF_PUSH_DELETE_LOCAL="${HF_PUSH_DELETE_LOCAL:-true}"
if [[ ${HF_PUSH_ENABLE,,} == true ]]; then
  # The in-run pusher only runs after training and its failures are non-fatal, so verify the token can
  # write and create the destination repo now (the pusher's own create_repo(exist_ok=True) is idempotent).
  : "${HF_TOKEN:?HF_PUSH_ENABLE=true requires HF_TOKEN in .env}"
  "${PY}" - "${HF_PUSH_REPO}" "${HF_PUSH_PRIVATE}" <<'PY'
import os
import sys

from huggingface_hub import HfApi

repo, private = sys.argv[1], sys.argv[2].lower() == "true"
api = HfApi(token=os.environ["HF_TOKEN"])
who = api.whoami()
token = who.get("auth", {}).get("accessToken", {})
scoped = {p for s in token.get("fineGrained", {}).get("scoped", []) for p in s.get("permissions", [])}
if token.get("role") != "write" and "repo.write" not in scoped:
    raise SystemExit(f"FATAL: HF token for {who['name']} lacks write access (role={token.get('role')})")
api.create_repo(repo_id=repo, repo_type="model", private=private, exist_ok=True)
print(f"DISTILL_ONE hf_push_preflight_ok user={who['name']} repo={repo} private={private}")
PY
fi
export PYTHON_BIN="${PY}"
echo "DISTILL_ONE launch exp=${EXP_NAME} bs=${TRAIN_BATCH_SIZE} steps=${TOTAL_TRAINING_STEPS} epochs_cap=${TOTAL_EPOCHS} lr=${LR} warmup=${LR_WARMUP_STEPS} ${LR_SCHEDULER_TYPE}->min_ratio ${MIN_LR_RATIO} kl_chunk=${FULL_VOCAB_KL_CHUNK_SIZE} hf_push=${HF_PUSH_ENABLE}:${HF_PUSH_REPO}"
exec bash rl-distill-scripts/gemma4_topk_distill_fsdp2.sh
