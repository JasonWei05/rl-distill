#!/usr/bin/env bash
# fkl_loop.sh: every 5 minutes, per level 1..4 of the approach-2 starting models: once the level's four SFT runs are
# done, export them (export_sft.sh) and launch chess-a2-fkl-l<level>-a (4 GPUs: traces of the 10m + evaluations of the
# four); once the traces' meta.json is on S3, launch chess-a2-fkl-l<level>-b (4 GPUs: the three forward-KL runs +
# evaluations); plans fkl_plans/ (mk_fkl_plans.py), code SFT_REF, within CAP GPUs over ledger.jsonl's live pods.
# Log fkl_loop.log. Stop: touch STOP_FKL. Ends by itself when all eight pods are launched. Never start a second one.
cd "$(dirname "$0")"
S=s3://scale-ml/genai/rl-distill/synth; W=/mnt/efs/jasonwei/rl-distill-fixes/rl-distill-scripts/synth
log() { echo "$(date -u +%FT%TZ) $*" >> fkl_loop.log; }
used() { python3 - <<'PY'
import json, subprocess
live = set(subprocess.run(["tmux", "ls", "-F", "#{session_name}"], capture_output=True, text=True).stdout.split())
print(sum(r["gpus"] for r in map(json.loads, open("ledger.jsonl")) if "rl-" + r["tag"] in live))
PY
}
launch() {  # <tag>
  local tag=$1 u; u=$(used)
  if [ $((u + 4)) -gt "$(cat CAP)" ]; then log "$tag waits: $u GPUs in use"; return 1; fi
  if ls -d /mnt/efs/jasonwei/rl-distill/.scale_train_supervisors/$tag-202* >/dev/null 2>&1 || tmux has-session -t "=rl-$tag" 2>/dev/null; then log "SKIP $tag: launched before"; return 1; fi
  (cd $W && CODE_REF=$(cat /mnt/efs/jasonwei/figs/a2/SFT_REF) TAG=$tag GPUS=4 PLAN=/mnt/efs/jasonwei/figs/a2/fkl_plans/$tag.json DEADLINE_HOURS=24 bash launch_synth_st.sh) < /dev/null 2>&1 | tail -n 1 | cut -c1-200 >> fkl_loop.log
  echo "{\"tag\": \"$tag\", \"plan\": \"/mnt/efs/jasonwei/figs/a2/fkl_plans/$tag.json\", \"gpus\": 4, \"code\": \"$(cat SFT_REF)\", \"round\": \"fkl\", \"at\": \"$(date -u +%FT%TZ)\"}" >> ledger.jsonl
  log "launched $tag ($u GPUs were in use)"
}
log "fkl loop started, pid $$"
while [ ! -f STOP_FKL ]; do
  left=0
  for level in 1 2 3 4; do
    for part in a b; do
      tag=chess-a2-fkl-l$level-$part
      grep -q "\"tag\": \"$tag\"" ledger.jsonl && continue
      left=$((left + 1))
      if [ $part = a ]; then
        bash export_sft.sh $level > /tmp/synth/a2/export_l$level.out 2>&1 < /dev/null || continue
        launch $tag
      else
        env -u AWS_PROFILE aws s3 ls $S/fkl/traces_a2l${level}_10m_b1b2b3_1024k/meta.json >/dev/null 2>&1 || continue
        launch $tag
      fi
    done
  done
  [ $left = 0 ] && break
  sleep 300
done
log "fkl loop ends (left $left)"
