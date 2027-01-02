#!/usr/bin/env bash
# export_sft.sh <level>: the level's four fine-tuned models as model dirs chess/bases/a2l<level>_<size>@<steps>
# (export.py on CPU, as figs/tpp500/export_bases_x2.sh). Skips one that exists; refuses a run that is not finished.
set -euo pipefail
export AWS_DEFAULT_REGION=us-west-2; S=s3://scale-ml/genai/rl-distill/synth; level=$1
W=/mnt/efs/jasonwei/rl-distill-fixes/rl-distill-scripts/synth; PY=/mnt/efs/jasonwei/rl-distill/.venv/bin/python
declare -A STEPS=([1]=1250 [2]=2500 [3]=5000 [4]=10000) SET=([1]=chess_cot320k4x2s1250_noinj [2]=chess_cot320k4x2s2500_noinj [3]=chess_cot320k4x2s5000_noinj [4]=chess_cot320k4x2_noinj)
step=${STEPS[$level]}
grep "^$level " /mnt/efs/jasonwei/figs/a2/BASES | while read -r _ _ r suffix; do
  size=${r%%_*}; lr=${r#*_lr}; lr=${lr%%_*}
  base=chess/bases/a2l${level}_${size}@$step; run=runs/${SET[$level]}/sft/${r}${suffix}_sftlr$lr; tmp=/tmp/synth/a2/export/$level/$size
  if env -u AWS_PROFILE aws s3 ls $S/$base/config.json >/dev/null 2>&1; then echo "EXISTS $base"; continue; fi
  env -u AWS_PROFILE aws s3 ls $S/$run/DONE >/dev/null || { echo "$run is not finished"; exit 1; }
  rm -rf $tmp; mkdir -p $tmp/$run/ckpt
  env -u AWS_PROFILE aws s3 cp --only-show-errors $S/$run/run.json $tmp/$run/run.json
  env -u AWS_PROFILE aws s3 cp --only-show-errors $S/$run/ckpt/$step.safetensors $tmp/$run/ckpt/$step.safetensors
  (cd $tmp && CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$W:/tmp/jw_chess/pylib $PY $W/export.py --run $run --step $step --out $tmp/hf </dev/null)
  python3 /mnt/efs/jasonwei/figs/a2/fix_synth.py $tmp/hf/synth.json
  AWS_PROFILE=ml-worker aws s3 cp --recursive --only-show-errors --exclude config.json $tmp/hf/ $S/$base/
  AWS_PROFILE=ml-worker aws s3 cp --only-show-errors $tmp/hf/config.json $S/$base/config.json
  echo "exported $base"
  rm -rf $tmp
done
