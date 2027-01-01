"""results.py: the approach-2 starting models' table: pass@1 and pass@16 per band (B1-B3, 300 validation puzzles, 64
samples; fkl_eval.py) of each level's four fine-tuned models and three start-matched students, with the gap to the
level's 10m. Reads fkl/evals_a2/l<L>_<size>/eval_n64.json and runs/fkl_a2/a2l<L>_10m_to_<size>_*/eval_n64.json from S3
(instance role); prints a table, writes results.json next to this file."""
import json, os, subprocess
S = "s3://scale-ml/genai/rl-distill/synth"
env = {k: v for k, v in os.environ.items() if k != "AWS_PROFILE"}
sh = lambda *a: subprocess.run(["aws", "s3", *a], capture_output=True, text=True, env=env).stdout
def get(path):
    t = sh("cp", f"{S}/{path}", "-")
    if not t: return None
    r = json.loads(t)["bands"]
    return {b: (100 * r[b]["pass@k"][0], 100 * r[b]["pass@k"][15]) for b in ("B1", "B2", "B3")}
runs = [l.split()[-1].strip("/") for l in sh("ls", f"{S}/runs/fkl_a2/").splitlines()]
out = {}
for L in (1, 2, 3, 4):
    rows = {f"{s} sft": get(f"fkl/evals_a2/l{L}_{s}/eval_n64.json") for s in ("10m", "20m", "50m", "100m")}
    for s in ("20m", "50m", "100m"):
        for steps, label in ((8000, "matched"), (16000, "matched 16k")):
            m = [r for r in runs if r.startswith(f"a2l{L}_10m_to_{s}_b128_s{steps}_")]
            rows[f"{s} {label}"] = get(f"runs/fkl_a2/{m[0]}/eval_n64.json") if m else None
    out[L] = rows
    ref = rows["10m sft"]
    print(f"level {L}   pass@1 / pass@16 (gap to the 10m at pass@1)")
    for name, r in rows.items():
        if r is None: print(f"  {name:17s} pending"); continue
        print(f"  {name:17s} " + "   ".join(f"{b} {r[b][0]:5.1f} / {r[b][1]:5.1f} ({r[b][0] - ref[b][0]:+5.1f})" if ref else f"{b} {r[b][0]:5.1f} / {r[b][1]:5.1f}" for b in r))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w"), indent=1)
