"""fix_synth.py <synth.json>: an exported approach-2 model's synth.json made loadable against the chess_rl5 band data
and the other a2 models (data.same_build compares the whole sft section but max_steps / stop_at / screen_split): the
config's sft decay_steps / save_every / screen_every are set to chess_cot320k4x2_noinj's (10000 / 1000 / 2000) and the
run's real values are kept under sft.schedule. The weights are untouched."""
import json, sys
REF = {"decay_steps": 10000, "save_every": 1000, "screen_every": 2000}
s = json.load(open(sys.argv[1]))
sft = s["config"]["sft"]
if "schedule" not in s["sft"]:
    s["sft"]["schedule"] = {"config": s["config"]["name"], **{k: sft[k] for k in (*REF, "max_steps")}}
    sft.update(REF)
    json.dump(s, open(sys.argv[1], "w"), indent=1)
print(s["sft"]["schedule"])
