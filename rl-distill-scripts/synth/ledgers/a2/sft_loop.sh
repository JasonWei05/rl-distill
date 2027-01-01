#!/usr/bin/env bash
# sft_loop.sh: every 5 minutes, for each base of BASES (level, pretraining config, run, suffix) whose pretraining run
# has NOCOT.json on S3 and whose SFT pod (chess-a2-sft-l<level>-<size>) was never launched: copy its export to
# chess/bases_pt/<run><suffix> (figs/tpp100/copy_base.sh) and launch its SFT (launch_sft.sh, code SFT_REF), while the
# live chess-a2-* pods of ledger.jsonl hold at most CAP GPUs (32: this task's cap, on top of the distillations' 56).
# Log sft_loop.log. Stop: touch STOP_SFT. Ends by itself when all 16 SFT pods are launched. Never start a second one.
cd "$(dirname "$0")"
S=s3://scale-ml/genai/rl-distill/synth
echo "$(date -u +%FT%TZ) sft loop started, pid $$" >> sft_loop.log
while [ ! -f STOP_SFT ]; do
  left=0
  while read -r level cfg run suf <&3; do
    size=${run%%_*}; tag=chess-a2-sft-l$level-$size
    grep -q "\"tag\": \"$tag\"" ledger.jsonl 2>/dev/null && continue
    left=$((left + 1))
    env -u AWS_PROFILE aws s3 ls $S/runs/$cfg/pretrain/$run/NOCOT.json >/dev/null 2>&1 || continue
    used=$(python3 - <<'PY'
import json, subprocess
live = set(subprocess.run(["tmux", "ls", "-F", "#{session_name}"], capture_output=True, text=True).stdout.split())
print(sum(r["gpus"] for r in map(json.loads, open("ledger.jsonl")) if "rl-" + r["tag"] in live))
PY
)
    if [ $((used + 2)) -gt "$(cat CAP)" ]; then echo "$(date -u +%FT%TZ) $tag waits: $used GPUs in use" >> sft_loop.log; continue; fi
    /mnt/efs/jasonwei/figs/tpp100/copy_base.sh $cfg $run $suf >> sft_loop.log 2>&1 || { echo "$(date -u +%FT%TZ) copy failed: $run" >> sft_loop.log; continue; }
    bash launch_sft.sh "$(cat SFT_REF)" $level $run$suf < /dev/null 2>&1 | tail -n 1 | cut -c1-200 >> sft_loop.log
    echo "$(date -u +%FT%TZ) launched $tag ($used GPUs were in use)" >> sft_loop.log
  done 3< BASES
  [ $left = 0 ] && break
  sleep 300
done
echo "$(date -u +%FT%TZ) sft loop ends (left $left)" >> sft_loop.log
