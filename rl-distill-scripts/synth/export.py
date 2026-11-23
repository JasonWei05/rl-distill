"""A checkpoint of an SFT or pretraining run as an HF model directory (run.json's config, ckpt/<step>.safetensors; an SFT
run's also gets its task's tokenizer files), e.g. for their evaluation, transformers or sft.py --init.

    python export.py --run runs/chess/sft/model_20m_16B --step 384 --out runs/chess/sft/model_20m_16B/hf/384
"""

import argparse
import os

from safetensors.torch import load_file

from files import read_json
from model import save_model

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run = read_json(os.path.join(a.run, "run.json"))
    weights = load_file(os.path.join(a.run, "ckpt", f"{a.step}.safetensors"))
    at = {"run": a.run, "step": a.step}
    source = {"pretrain": {**at, **{k: run[k] for k in ("tokens", "lr", "seed")}}} if "tokens" in run else \
        {"sft": {**at, "init": run.get("init")}}
    save_model(a.out, weights, run["hf"], {"config": run["config"], **source})
