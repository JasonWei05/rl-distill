#!/usr/bin/env bash
# launch_small_sft.sh <code ref> <pretrain run>: export the run's final checkpoint (DONE at max_steps) to
# chess/bases_pt/<run> and launch its cot410 noinj SFT + eval_curve (VARIANTS=noinj plans/sft_plan_cot410.py) on a 2-GPU pod
# chess-pts-sft-<size>-<tokens> (borrowing false). The 20m / 32m models (11-23).
set -euo pipefail
CODE=$1; run=$2
SYN=$(cd "$(dirname "$0")" && pwd); PY=/mnt/efs/jasonwei/rl-distill/.venv/bin/python
S=s3://scale-ml/genai/rl-distill/synth; export AWS_PROFILE=ml-worker
done_json=$(aws s3 cp --only-show-errors $S/runs/chess_pretrain/pretrain/$run/DONE -)
grep -q max_steps <<<"$done_json" || { echo "$run ended $done_json" >&2; exit 1; }
step=$(grep -oE '"step": *[0-9]+' <<<"$done_json" | grep -oE '[0-9]+$')
T=/tmp/synth/export_small/$run; rm -rf $T; mkdir -p $T/ckpt
aws s3 cp --only-show-errors $S/runs/chess_pretrain/pretrain/$run/run.json $T/run.json
aws s3 cp --only-show-errors $S/runs/chess_pretrain/pretrain/$run/ckpt/$step.safetensors $T/ckpt/$step.safetensors
(cd $SYN && CUDA_VISIBLE_DEVICES= $PY export.py --run $T --step $step --out $T/hf >/dev/null)
$PY -c "import json; p='$T/hf/synth.json'; d=json.load(open(p)); d['pretrain']['run']='runs/chess_pretrain/pretrain/$run'; json.dump(d, open(p,'w'), indent=1)"
aws s3 sync --only-show-errors $T/hf $S/chess/bases_pt/$run
size=${run%%_*}; tok=$(cut -d_ -f2 <<<"$run" | tr 'A-Z' 'a-z'); tag=chess-pts-sft-$size-$tok
mkdir -p /tmp/synth/plans/small; VARIANTS=noinj $PY $SYN/plans/sft_plan_cot410.py /tmp/synth/plans/small $run >/dev/null
plan=/tmp/synth/plans/small/cot410-$size-$(cut -d_ -f2 <<<"$run").json
(cd $SYN && CODE_REF=$CODE TAG=$tag GPUS=2 PLAN=$plan ALLOW_BORROWING=false bash launch_synth_st.sh | tail -1)
rm -rf $T
