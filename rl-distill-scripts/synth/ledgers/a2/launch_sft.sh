#!/usr/bin/env bash
# launch_sft.sh <code ref> <level> <base>...: the SFT of each base (chess/bases_pt/<base>) of a level of the approach-2
# starting models on the doubled half-length traces at the base's pretraining rate, for the level's steps (1: 1,250,
# 2: 2,500, 3: 5,000, 4: 10,000: data chess_cot320k4x2s<steps>_noinj, level 4 chess_cot320k4x2_noinj), with its evaluation
# curve on the B1-B5 puzzles at five steps (plans/sft_plan_cot410.py): a two-GPU pod a base, TAG chess-a2-sft-l<level>-<size>,
# plans in /tmp/synth/a2/plans/sft-l<level>. Refuses a TAG that has a supervisor state dir or a tmux session. Appends to
# /mnt/efs/jasonwei/figs/a2/ledger.jsonl.
set -euo pipefail
ref=$1; level=$2; shift 2
declare -A SET=([1]=cot320k4x2s1250 [2]=cot320k4x2s2500 [3]=cot320k4x2s5000 [4]=cot320k4x2) EV=([1]=250 [2]=500 [3]=1000 [4]=2000)
set_=${SET[$level]}
PY=/mnt/efs/jasonwei/rl-distill/.venv/bin/python; W=/mnt/efs/jasonwei/rl-distill-fixes/rl-distill-scripts/synth
S=s3://scale-ml/genai/rl-distill/synth; P=/tmp/synth/a2/plans/sft-l$level; mkdir -p $P
AWS_PROFILE=ml-worker aws s3 ls $S/data/chess_${set_}_noinj/meta.json >/dev/null || { echo "no data/chess_${set_}_noinj on S3"; exit 1; }
for b in "$@"; do AWS_PROFILE=ml-worker aws s3 ls $S/chess/bases_pt/$b/config.json >/dev/null || { echo "no base $b"; exit 1; }; done
(cd $W && VARIANTS=noinj TRACES=$set_ EVERY=${EV[$level]} $PY plans/sft_plan_cot410.py $P "$@")
for b in "$@"; do
  size=${b%%_*}; tokens=${b#*_}; tokens=${tokens%%_*}; plan=$P/$set_-$size-$tokens.json; tag=chess-a2-sft-l$level-$size
  if ls -d /mnt/efs/jasonwei/rl-distill/.scale_train_supervisors/$tag-202* >/dev/null 2>&1 || tmux has-session -t "=rl-$tag" 2>/dev/null; then
    echo "SKIP $tag: launched before"; continue
  fi
  (cd $W && CODE_REF=$ref TAG=$tag GPUS=2 PLAN=$plan DEADLINE_HOURS=${DEADLINE_HOURS:-24} bash launch_synth_st.sh)
  echo "{\"tag\": \"$tag\", \"plan\": \"$plan\", \"gpus\": 2, \"code\": \"$ref\", \"round\": \"sft-l$level\", \"base\": \"$b\", \"at\": \"$(date -u +%FT%TZ)\"}" >> /mnt/efs/jasonwei/figs/a2/ledger.jsonl
  sleep 2
done
