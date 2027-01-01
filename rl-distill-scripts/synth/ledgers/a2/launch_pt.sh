#!/usr/bin/env bash
# launch_pt.sh <code ref> <level> ...: the pretraining plans of plans/a2_plan.py for these levels into
# /tmp/synth/a2/plans/l<levels>, then one supervised pod per plan (TAG chess-a2-..., GPUs: the most a job of the plan
# takes; borrowed capacity unless ALLOW_BORROWING=false). Refuses a TAG that has a supervisor state dir or a tmux session.
# Appends to /mnt/efs/jasonwei/figs/a2/ledger.jsonl. (figs/tpp500/launch_round.sh for this plan builder.)
set -euo pipefail
ref=$1; shift; levels="$*"
PY=/mnt/efs/jasonwei/rl-distill/.venv/bin/python; W=/mnt/efs/jasonwei/rl-distill-fixes/rl-distill-scripts/synth
P=/tmp/synth/a2/plans/l${levels// /}; mkdir -p $P
(cd $W && PYTHONPATH=/tmp/jw_chess/pylib $PY plans/a2_plan.py $P $levels)
for plan in $P/*.json; do
  name=$(basename $plan .json); tag=chess-${name#pt-}
  gpus=$(python3 -c "import json,sys; print(max(j['gpus'] for j in json.load(open(sys.argv[1]))['jobs']))" $plan)
  if ls -d /mnt/efs/jasonwei/rl-distill/.scale_train_supervisors/$tag-202* >/dev/null 2>&1 || tmux has-session -t "=rl-$tag" 2>/dev/null; then
    echo "SKIP $tag: launched before"; continue
  fi
  (cd $W && CODE_REF=$ref TAG=$tag GPUS=$gpus PLAN=$plan DEADLINE_HOURS=${DEADLINE_HOURS:-72} bash launch_synth_st.sh)
  echo "{\"tag\": \"$tag\", \"plan\": \"$plan\", \"gpus\": $gpus, \"code\": \"$ref\", \"levels\": \"$levels\", \"at\": \"$(date -u +%FT%TZ)\"}" >> /mnt/efs/jasonwei/figs/a2/ledger.jsonl
  sleep 2
done
