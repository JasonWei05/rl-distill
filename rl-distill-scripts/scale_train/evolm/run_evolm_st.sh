#!/usr/bin/env bash
# ScaleTrain pod entry for the EvoLM reproduction (arXiv 2506.16029; github.com/zhentingqi/evolm @ 4ef1df97, their litgpt fork for
# CPT and LLaMA-Factory fork for SFT, venv from rl-distill-scripts/evolm/setup_env_evolm.sh). One standard recipe on the 320BT bases:
# CPT FW8+FM42 (50B tokens, paper Table 6) -> SFT 100K x 1 epoch at global batch 64 (lr 1.25e-5 / 1e-5 / 7.5e-6 for 0.5B / 1B / 4B).
#   STAGE=data  download FineMath (finemath-3plus + infiwebmath-3plus) and FINEWEB_N_FILES evenly spaced FineWeb-Edu sample/350BT
#               files, tokenize them with their prepare recipe (Llama-2 tokenizer, eos-terminated docs; evolm/prepare_cpt_data.py) into the
#               layout MixedFW8FM42 reads (<root>/pretrain/train, <root>/continued_pretrain/finemath/train), sync to DATA_S3
#   STAGE=cpt   litgpt pretrain from the HF base (MODEL_SIZE/BASE_BT) on MixedFW8FM42; step checkpoints (model + Adam + dataloader
#               state) are mirrored to CPT_S3/ckpt by a sidecar and restored on relaunch (resume: auto); final -> HF -> CPT_S3/final-hf
#   STAGE=sft   LLaMA-Factory full SFT (ZeRO-3, bf16, template default, cutoff 2048) on mathaug-disjoint first_100k qwen_7B_solution,
#               HF result + trainer logs -> SFT_S3
# Each stage writes COMPLETE.json under its S3 prefix and is skipped when that marker exists. Smoke tests use the same paths
# with small knobs (FINEMATH_MAX_FILES, CPT_MAX_TOKENS, SFT_MAX_STEPS) and their own S3 tags.
#   launched by launch_evolm_st.sh
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "${PROJECT_ROOT}"
export PATH="${PROJECT_ROOT}/.venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
echo "EVOLM_START $(date -u +%FT%TZ) host=$(hostname) stage=${STAGE:-unset} nproc=$(nproc) mem_gb=$(free -g | awk '/Mem:/{print $2}') tmp_free_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)"
if [ -n "${CODE_S3_URI:-}" ]; then
  AWS_BIN="$(command -v aws || echo "${PROJECT_ROOT}/.venv/bin/aws")"
  "${AWS_BIN}" s3 cp --only-show-errors "${CODE_S3_URI}" /tmp/rl-distill-code.tar.gz
  tar -xzf /tmp/rl-distill-code.tar.gz --unlink-first --recursive-unlink -C "${PROJECT_ROOT}"
  echo "CODE_REFRESHED $(sha256sum /tmp/rl-distill-code.tar.gz | cut -c1-16)"
fi
STAGE="${STAGE:?STAGE=data|cpt|sft}"
if [ -f .env ]; then set -a; source .env; set +a; fi
: "${HF_TOKEN:?HF_TOKEN missing (forward it with --dotenv-keys)}"
: "${WANDB_API_KEY:?WANDB_API_KEY missing (forward it with --dotenv-keys)}"
EVOLM_S3="${EVOLM_S3:-s3://scale-ml/genai/rl-distill/evolm}"
EVOLM_CODE_URI="${EVOLM_CODE_URI:-${EVOLM_S3}/code/evolm-4ef1df97-trainers.tar.gz}"
export PATH="${HOME}/.local/bin:/root/.local/bin:${PATH}"
command -v uv >/dev/null 2>&1 || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="${HOME}/.local/bin:${PATH}"; }
command -v aws >/dev/null || { echo "FATAL: aws CLI missing" >&2; exit 2; }
export EVOLM_SRC=/tmp/evolm VENV="${VENV:-/tmp/.venv-evolm}"
if [ ! -d "${EVOLM_SRC}/pretrain/lit-trainer" ]; then
  mkdir -p "${EVOLM_SRC}"; aws s3 cp --only-show-errors "${EVOLM_CODE_URI}" /tmp/evolm-code.tar.gz; tar -xzf /tmp/evolm-code.tar.gz -C "${EVOLM_SRC}"
fi
[ -x "${VENV}/bin/python" ] || bash rl-distill-scripts/evolm/setup_env_evolm.sh
export PATH="${VENV}/bin:${PATH}"; source "${VENV}/bin/activate"
if [ -x /usr/local/cuda/bin/nvcc ]; then export CUDA_HOME="${CUDA_HOME:-$(readlink -f /usr/local/cuda)}"; fi
export HF_HOME=/tmp/hf_cache HF_HUB_CACHE=/tmp/hf_cache/hub HF_HUB_ENABLE_HF_TRANSFER=1 WANDB_DIR=/tmp/wandb TRITON_CACHE_DIR=/tmp/triton_cache
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${NETWORK_INTERFACE_NAME:-eth0}}" NCCL_SOCKET_FAMILY="${NCCL_SOCKET_FAMILY:-AF_INET6}" GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${NETWORK_INTERFACE_NAME:-eth0}}"
LIT="${EVOLM_SRC}/pretrain/lit-trainer"; LF="${EVOLM_SRC}/finetune/llama-factory"
n_gpus="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"; unset CUDA_VISIBLE_DEVICES
need_disk() { local free_gb; free_gb="$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)"; (( free_gb >= $1 )) || { echo "FATAL: /tmp has ${free_gb} GB free; need >= $1 GB" >&2; exit 2; }; }
marker() { printf '%s\n' "$2" > /tmp/evolm_marker.json; aws s3 cp --only-show-errors /tmp/evolm_marker.json "$1/COMPLETE.json"; }
hf_snapshot() {  # hf_snapshot <repo> <local dir> [allow pattern...]: public EvoLM / dataset repos
  python - "$@" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, local, *patterns = sys.argv[1:]
snapshot_download(repo, local_dir=local, allow_patterns=patterns or None, max_workers=16)
EOF
}

DATA_TAG="${DATA_TAG:-mixedfw8fm42-llama2-v1}"; DATA_S3="${EVOLM_S3}/cpt-data/${DATA_TAG}"
TOKENIZER_DIR=/tmp/evolm_tokenizer   # Llama-2 tokenizer as shipped with every EvoLM checkpoint (= meta-llama/Llama-2-7b-hf's)

# --- data: tokenized CPT mixture ---------------------------------------------------------------------------------------------
if [ "${STAGE}" = data ]; then
  if aws s3 ls "${DATA_S3}/COMPLETE.json" >/dev/null 2>&1; then echo "EVOLM data: ${DATA_S3} complete -> skipping"; exit 0; fi
  need_disk "${DATA_MIN_DISK_GB:-600}"
  hf_snapshot zhenting/evolm-0.5B-320BT "${TOKENIZER_DIR}" "tokenizer*" "special_tokens_map.json" "generation_config.json"
  python - <<EOF
import os
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
def files(repo, prefix):
    return sorted(f.path for f in api.list_repo_tree(repo, path_in_repo=prefix, repo_type="dataset", recursive=True) if f.path.endswith(".parquet"))
fm_max = int("${FINEMATH_MAX_FILES:-0}")
fm = [(p, "/tmp/evolm_raw/finemath") for sub in ("finemath-3plus", "infiwebmath-3plus") for p in files("HuggingFaceTB/finemath", sub)[: fm_max or None]]
fw_all = files("HuggingFaceFW/fineweb-edu", "sample/350BT"); n = int("${FINEWEB_N_FILES:-16}")
fw = [(fw_all[round(i * (len(fw_all) - 1) / max(n - 1, 1))], "/tmp/evolm_raw/fineweb") for i in range(n)]   # evenly spaced over the dumps
for path, root in fm + fw:
    repo = "HuggingFaceTB/finemath" if root.endswith("finemath") else "HuggingFaceFW/fineweb-edu"
    hf_hub_download(repo, path, repo_type="dataset", local_dir=root)
print(f"EVOLM data: downloaded {len(fm)} FineMath + {len(fw)} FineWeb-Edu parquet files")
EOF
  export TMPDIR=/tmp/evolm_litdata_tmp DATA_OPTIMIZER_CACHE_FOLDER=/tmp/evolm_litdata_cache; mkdir -p "${TMPDIR}" "${DATA_OPTIMIZER_CACHE_FOLDER}"
  export DATA_OPTIMIZER_DATA_CACHE_FOLDER=/tmp/evolm_litdata_dcache
  # their prepare_{finemath,fineweb}.py recipe, minus the per-worker cache wipe that races (rl-distill-scripts/evolm/prepare_cpt_data.py)
  python rl-distill-scripts/evolm/prepare_cpt_data.py --input-dir /tmp/evolm_raw/finemath --output-dir /tmp/evolm_data/continued_pretrain/finemath/train --tokenizer-dir "${TOKENIZER_DIR}"
  python rl-distill-scripts/evolm/prepare_cpt_data.py --input-dir /tmp/evolm_raw/fineweb --output-dir /tmp/evolm_data/pretrain/train --tokenizer-dir "${TOKENIZER_DIR}"
  stats="$(python - <<'EOF'
import json
out = {}
for name, d in [("finemath", "/tmp/evolm_data/continued_pretrain/finemath/train"), ("fineweb_edu", "/tmp/evolm_data/pretrain/train")]:
    chunks = json.load(open(f"{d}/index.json"))["chunks"]
    out[name] = {"tokens": sum(c["dim"] for c in chunks), "chunks": len(chunks)}
print(json.dumps(out))
EOF
)"
  echo "EVOLM data: tokens ${stats}"
  aws s3 sync --only-show-errors /tmp/evolm_data "${DATA_S3}"
  marker "${DATA_S3}" "{\"done\": \"$(date -u +%FT%TZ)\", \"tokens\": ${stats}, \"fineweb_n_files\": ${FINEWEB_N_FILES:-16}, \"finemath_max_files\": ${FINEMATH_MAX_FILES:-0}}"
  echo "EVOLM_DONE stage=data ${DATA_S3}"; exit 0
fi

# --- cpt: litgpt continued pre-training --------------------------------------------------------------------------------------
if [ "${STAGE}" = cpt ]; then
  MODEL_SIZE="${MODEL_SIZE:-0.5B}"; BASE_BT="${BASE_BT:-320BT}"
  case "${MODEL_SIZE}" in   # paper Table 6 (pre-training = continued pre-training hyperparameters)
    0.5B) LIT_NAME=myllama-500M; LR_DEFAULT=2.5e-4; MIN_LR_DEFAULT=2.5e-5; GB_DEFAULT=512 ;;
    1B)   LIT_NAME=myllama-1B;   LR_DEFAULT=2e-4;   MIN_LR_DEFAULT=2e-5;   GB_DEFAULT=512 ;;
    *) echo "FATAL: MODEL_SIZE must be 0.5B or 1B" >&2; exit 2 ;;
  esac
  LR="${LR:-${LR_DEFAULT}}"; MIN_LR="${MIN_LR:-${MIN_LR_DEFAULT}}"; GLOBAL_BATCH="${GLOBAL_BATCH:-${GB_DEFAULT}}"
  MICRO_BATCH="${MICRO_BATCH:-16}"; CPT_MAX_TOKENS="${CPT_MAX_TOKENS:-50000000000}"; SAVE_INTERVAL="${SAVE_INTERVAL:-4000}"
  RUN_NAME="${RUN_NAME:-${MODEL_SIZE}-${BASE_BT}-cpt-MixedFW8FM42}"; CPT_S3="${CPT_S3:-${EVOLM_S3}/cpt/${RUN_NAME}}"
  if aws s3 ls "${CPT_S3}/COMPLETE.json" >/dev/null 2>&1; then echo "EVOLM cpt: ${CPT_S3} complete -> skipping"; exit 0; fi
  aws s3 ls "${DATA_S3}/COMPLETE.json" >/dev/null 2>&1 || { echo "FATAL: ${DATA_S3} incomplete (run STAGE=data)" >&2; exit 2; }
  need_disk "${CPT_MIN_DISK_GB:-500}"
  aws s3 sync --only-show-errors "${DATA_S3}" /tmp/evolm_data --exclude COMPLETE.json
  OUT=/tmp/evolm_cpt/out; INIT_ROOT=/tmp/evolm_cpt/init; mkdir -p "${OUT}"
  # the base, converted to litgpt format; its HF config + tokenizer are copied into every checkpoint (tokenizer_dir)
  ( cd "${LIT}" && litgpt download "zhenting/evolm-${MODEL_SIZE}-${BASE_BT}" --checkpoint_dir "${INIT_ROOT}" --model_name "${LIT_NAME}" )
  INIT_DIR="${INIT_ROOT}/zhenting/evolm-${MODEL_SIZE}-${BASE_BT}"; test -s "${INIT_DIR}/lit_model.pth"
  restore() {  # newest step checkpoint whose upload completed (or CPT_RESTORE_STEP) -> resume_args
    rm -rf "${OUT}"; mkdir -p "${OUT}"; resume_args=(--initial_checkpoint_dir "${INIT_DIR}")
    local steps last
    steps="$(aws s3 ls "${CPT_S3}/ckpt/" 2>/dev/null | awk '{print $2}' | tr -d / | grep '^step-' | sort -r || true)"
    [ -n "${CPT_RESTORE_STEP:-}" ] && steps="${CPT_RESTORE_STEP}"
    for last in ${steps}; do
      aws s3 ls "${CPT_S3}/ckpt/${last}/_UPLOADED" >/dev/null 2>&1 || continue
      aws s3 sync --only-show-errors "${CPT_S3}/ckpt/${last}" "${OUT}/${last}" --exclude _UPLOADED
      resume_args=(--resume auto); echo "EVOLM cpt: resuming from ${CPT_S3}/ckpt/${last}"; return
    done
  }
  train() {
    python - "${LIT}/config_hub/custom_configs/continued_pretrain/example.yaml" /tmp/evolm_cpt/cpt.yaml <<EOF
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
cfg.update(model_name="${LIT_NAME}", out_dir="${OUT}", precision="bf16-mixed", initial_checkpoint_dir=None, resume=False,
           data={"class_path": "litgpt.data.MixedFW8FM42", "init_args": {"data_path": "/tmp/evolm_data"}},
           devices="auto", num_nodes=1, tokenizer_dir="${INIT_DIR}", logger_name="wandb", logger_run_id="${RUN_NAME}", seed=42)
cfg["train"].update(save_interval=int("${SAVE_INTERVAL}"), global_batch_size=int("${GLOBAL_BATCH}"), micro_batch_size=int("${MICRO_BATCH}"),
                    lr_warmup_ratio=0.1, max_tokens=int("${CPT_MAX_TOKENS}"), max_seq_length=2048, max_norm=1.0, min_lr=float("${MIN_LR}"))
cfg["optimizer"]["init_args"].update(lr=float("${LR}"), weight_decay=0.1, betas=[0.9, 0.95])
yaml.safe_dump(cfg, open(sys.argv[2], "w"), sort_keys=False)
print(yaml.safe_dump(cfg, sort_keys=False))
EOF
    # sidecar: mirror each finished step checkpoint (lit_model.pth + configs; model_config.yaml is written last) to S3, then _UPLOADED
    rm -f /tmp/evolm_cpt/STOP_SIDECAR
    ( while :; do
        for d in "${OUT}"/step-*; do
          [ -s "${d}/model_config.yaml" ] && [ ! -e "${d}/.uploaded" ] || continue
          s1="$(stat -c %s "${d}/lit_model.pth")"; sleep 30; [ "${s1}" = "$(stat -c %s "${d}/lit_model.pth")" ] || continue
          step="$(basename "${d}")"
          aws s3 sync --only-show-errors "${d}" "${CPT_S3}/ckpt/${step}" && echo "{}" | aws s3 cp - "${CPT_S3}/ckpt/${step}/_UPLOADED" && touch "${d}/.uploaded" && echo "EVOLM cpt: uploaded ${step}"
        done
        [ -e /tmp/evolm_cpt/STOP_SIDECAR ] && exit 0; sleep 60
      done ) &
    local sidecar=$!
    echo "EVOLM cpt: start $(date -u +%FT%TZ) gpus=${n_gpus} run=${RUN_NAME} ${resume_args[*]}"
    ( cd "${LIT}" && litgpt pretrain --config /tmp/evolm_cpt/cpt.yaml "${resume_args[@]}" )
    touch /tmp/evolm_cpt/STOP_SIDECAR; wait "${sidecar}" || true
    # the final weights go up before conversion, so a relaunch never retrains a finished run
    aws s3 sync --only-show-errors "${OUT}/final" "${CPT_S3}/final-lit" && echo "{}" | aws s3 cp - "${CPT_S3}/final-lit/_UPLOADED"
  }
  if aws s3 ls "${CPT_S3}/final-lit/_UPLOADED" >/dev/null 2>&1; then
    echo "EVOLM cpt: training already finished -> converting ${CPT_S3}/final-lit"
    rm -rf "${OUT}"; aws s3 sync --only-show-errors "${CPT_S3}/final-lit" "${OUT}/final" --exclude _UPLOADED
  else
    restore; train
    if [ "${CPT_SMOKE_RESUME:-0}" = 1 ]; then   # smoke: restore CPT_RESTORE_STEP from S3 and train to the end again
      CPT_RESTORE_STEP="${CPT_RESTORE_STEP:?CPT_SMOKE_RESUME=1 needs CPT_RESTORE_STEP}"; restore; train
    fi
  fi
  # final -> HF exactly as their jobs/convert_ckpts/convert_from_lit.sh (convert_from_litgpt writes config.json + the tokenizer;
  # HF -> lit -> HF of the 0.5B base was checked bit-exact, logits identical)
  rm -rf "${OUT}/final-converted" "${OUT}/final-hf"
  ( cd "${LIT}" && litgpt convert_from_litgpt "${OUT}/final" "${OUT}/final-converted" )
  ( cd "${LIT}" && python scripts/make_hf_model.py --lit_convert_out_dir "${OUT}/final-converted" --save_dir "${OUT}/final-hf" --disable_test_vllm )
  aws s3 sync --only-show-errors "${OUT}/final-hf" "${CPT_S3}/final-hf"
  marker "${CPT_S3}" "{\"done\": \"$(date -u +%FT%TZ)\", \"hf\": \"${CPT_S3}/final-hf\", \"max_tokens\": ${CPT_MAX_TOKENS}, \"lr\": ${LR}, \"global_batch\": ${GLOBAL_BATCH}}"
  echo "EVOLM_DONE stage=cpt ${CPT_S3}"; exit 0
fi

# --- sft: LLaMA-Factory full fine-tune ---------------------------------------------------------------------------------------
if [ "${STAGE}" = sft ]; then
  MODEL_SIZE="${MODEL_SIZE:?MODEL_SIZE=0.5B|1B|4B}"; SFT_BASE="${SFT_BASE:?SFT_BASE=<HF repo id> or s3://.../final-hf}"
  case "${MODEL_SIZE}" in 0.5B) LR_DEFAULT=1.25e-5; PD_DEFAULT=16 ;; 1B) LR_DEFAULT=1e-5; PD_DEFAULT=16 ;; 4B) LR_DEFAULT=7.5e-6; PD_DEFAULT=4 ;;
    *) echo "FATAL: MODEL_SIZE must be 0.5B, 1B or 4B" >&2; exit 2 ;; esac
  LR="${LR:-${LR_DEFAULT}}"; GLOBAL_BATCH="${GLOBAL_BATCH:-64}"; PER_DEVICE="${PER_DEVICE:-${PD_DEFAULT}}"
  (( GLOBAL_BATCH % (PER_DEVICE * n_gpus) == 0 )) || { echo "FATAL: batch ${GLOBAL_BATCH} not divisible by ${PER_DEVICE} x ${n_gpus} GPUs" >&2; exit 2; }
  GRAD_ACCUM=$(( GLOBAL_BATCH / (PER_DEVICE * n_gpus) ))
  RUN_NAME="${RUN_NAME:-${MODEL_SIZE}-sft-bs${GLOBAL_BATCH}-lr${LR}}"; SFT_S3="${SFT_S3:-${EVOLM_S3}/sft/${RUN_NAME}}"
  if aws s3 ls "${SFT_S3}/COMPLETE.json" >/dev/null 2>&1; then echo "EVOLM sft: ${SFT_S3} complete -> skipping"; exit 0; fi
  need_disk 200
  BASE_DIR=/tmp/evolm_sft/base
  case "${SFT_BASE}" in s3://*) aws s3 sync --only-show-errors "${SFT_BASE}" "${BASE_DIR}" ;; *) hf_snapshot "${SFT_BASE}" "${BASE_DIR}" ;; esac
  python rl-distill-scripts/evolm/make_sft_dataset.py --out-dir /tmp/evolm_sft/data
  python - /tmp/evolm_sft/sft.yaml <<EOF
import sys, yaml
cfg = dict(model_name_or_path="${BASE_DIR}", stage="sft", do_train=True, finetuning_type="full",
           deepspeed="${LF}/config_hub/official_configs/deepspeed/ds_z3_config.json",
           dataset="sampled500k_first100k_qwen7b", dataset_dir="/tmp/evolm_sft/data", template="default", cutoff_len=2048,
           max_samples=1000000000, overwrite_cache=True, preprocessing_num_workers=16,
           output_dir="/tmp/evolm_sft/out", logging_steps=10, save_strategy="no", plot_loss=False, overwrite_output_dir=True,
           per_device_train_batch_size=int("${PER_DEVICE}"), gradient_accumulation_steps=int("${GRAD_ACCUM}"),
           learning_rate=float("${LR}"), num_train_epochs=1.0, lr_scheduler_type="cosine", warmup_ratio=0.1, bf16=True,
           ddp_timeout=180000000, do_eval=False, report_to="wandb", run_name="${RUN_NAME}", seed=42)
if int("${SFT_MAX_STEPS:-0}"):   # smoke: stop early; with SFT_WARMUP_STEPS = the full run's ceil(0.1 x steps) the lr follows it exactly
    cfg["max_steps"] = int("${SFT_MAX_STEPS:-0}")
if int("${SFT_WARMUP_STEPS:-0}"):
    cfg["warmup_steps"] = int("${SFT_WARMUP_STEPS:-0}")
yaml.safe_dump(cfg, open(sys.argv[1], "w"), sort_keys=False); print(yaml.safe_dump(cfg, sort_keys=False))
EOF
  echo "EVOLM sft: start $(date -u +%FT%TZ) gpus=${n_gpus} per_device=${PER_DEVICE} grad_accum=${GRAD_ACCUM} global_batch=${GLOBAL_BATCH} lr=${LR} base=${SFT_BASE}"
  export WANDB_PROJECT="${WANDB_PROJECT:-evolm-repro}"
  ( cd "${LF}" && torchrun --nproc_per_node "${n_gpus}" --master_port "${MASTER_PORT:-29511}" src/llamafactory/launcher.py /tmp/evolm_sft/sft.yaml )
  aws s3 sync --only-show-errors /tmp/evolm_sft/out "${SFT_S3}" --exclude "checkpoint-*"
  marker "${SFT_S3}" "{\"done\": \"$(date -u +%FT%TZ)\", \"base\": \"${SFT_BASE}\", \"lr\": ${LR}, \"global_batch\": ${GLOBAL_BATCH}, \"gpus\": ${n_gpus}, \"per_device\": ${PER_DEVICE}, \"grad_accum\": ${GRAD_ACCUM}}"
  echo "EVOLM_DONE stage=sft ${SFT_S3}"; exit 0
fi
echo "FATAL: unknown STAGE=${STAGE}" >&2; exit 2
