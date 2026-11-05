#!/usr/bin/env bash
set -euo pipefail
# Isolated env for the EvoLM reproduction (arXiv 2506.16029, github.com/zhentingqi/evolm @ 4ef1df97): their litgpt fork (CPT) and
# LLaMA-Factory fork (SFT) in ONE venv, pinned to what the published checkpoints were made with (SFT config.json: transformers
# 4.46.1; litgpt fork: torch <= 2.4.1, lightning 2.4.0, jsonargparse <= 4.32.1; LLaMA-Factory 0.9.2.dev0 range checks).
# Neither fork is installed with its own deps: lit-trainer's lightning-thunder is an unpinned git dep (unused), and
# llama-factory's gradio / fastapi are only needed by the webui / api (we launch src/llamafactory/launcher.py with torchrun).
#
#   EVOLM_SRC=/mnt/efs/jasonwei/evolm VENV=/tmp/.venv-evolm bash rl-distill-scripts/evolm/setup_env_evolm.sh
# EVOLM_SRC must contain pretrain/lit-trainer and finetune/llama-factory (the pods unpack the pinned tarball into /tmp/evolm).
EVOLM_SRC="${EVOLM_SRC:?EVOLM_SRC (checkout of zhentingqi/evolm) required}"
VENV="${VENV:-/tmp/.venv-evolm}"
export UV_HTTP_TIMEOUT=600
PT_INDEX="https://download.pytorch.org/whl/cu124"   # torch 2.4.1 cu124 runs on the p5 fleet's CUDA 12.8 driver

echo "### [$(date +%H:%M:%S)] create venv ${VENV}"
uv venv "${VENV}" --python 3.10
source "${VENV}/bin/activate"
uv pip install "torch==2.4.1" --index-url "${PT_INDEX}"
uv pip install \
  "lightning==2.4.0" "lightning-utilities" "jsonargparse[signatures]==4.32.1" "numpy<2.0" "torchmetrics>=1.3.1" \
  "huggingface_hub[hf_transfer]>=0.23.5,<0.27" "safetensors>=0.4.3" "tqdm" "sentencepiece>=0.2.0" "requests" "zstandard" \
  "pandas>=2.0.0" "pyarrow>=15.0.2" "filelock==3.17.0" "boto3==1.36.16" "uvloop" "wandb" \
  "transformers==4.46.1" "tokenizers==0.20.3" "datasets==3.1.0" "accelerate==1.0.1" "peft==0.12.0" "trl==0.9.6" \
  "deepspeed==0.14.4" "scipy" "einops" "tiktoken" "protobuf" "pyyaml" "fire" "packaging" "matplotlib>=3.7.0" "av" "tyro<0.9.0" \
  "math-verify" "ninja" "awscli" "setuptools<75"
uv pip install --no-deps -e "${EVOLM_SRC}/pretrain/lit-trainer" -e "${EVOLM_SRC}/finetune/llama-factory"
python - <<'EOF'
import torch, lightning, transformers, deepspeed, litgpt, llamafactory
from litgpt.config import Config
from llamafactory.train.tuner import run_exp  # noqa: F401  (the torchrun entry point)
assert torch.__version__.startswith("2.4.1") and transformers.__version__ == "4.46.1", (torch.__version__, transformers.__version__)
print("EVOLM_ENV_OK torch", torch.__version__, "lightning", lightning.__version__, "transformers", transformers.__version__,
      "deepspeed", deepspeed.__version__, "myllama-500M", Config.from_name("myllama-500M").n_embd)
EOF
