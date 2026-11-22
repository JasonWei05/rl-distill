"""B1-B5 results of the cot410 SFT runs (inj / noinj) from S3, next to the old-trace SFT (chess_big_bos sft16)."""
import json, os, re, subprocess, sys
S3 = "s3://scale-ml/genai/rl-distill/synth/runs"
L = "/tmp/jw_chess/cot410/results"
RUNS = [f"{s}_{t}_lr{lr}_s0" for t in ("1B", "5B") for s, lr in (("50m", "0.004"), ("100m", "0.004"), ("200m", "0.002"), ("410m", "0.002"))]
env = {**os.environ, "AWS_PROFILE": "ml-worker"}
for d in ("chess_cot410_inj/sft_eval", "chess_cot410_noinj/sft_eval", "chess_big_bos/sft16_eval"):
    subprocess.run(["aws", "s3", "sync", "--only-show-errors", "--exclude", "*", "--include", "*/step*.json", "--include", "*/DONE",
                    f"{S3}/{d}", f"{L}/{d}"], env=env)
def curve(d, name):
    p = f"{L}/{d}/{name}"
    if not os.path.isdir(p):
        return {}, False
    out = {}
    for f in os.listdir(p):
        m = re.match(r"step(\d+)\.json$", f)
        if m:
            r = json.load(open(f"{p}/{f}"))
            out[int(m.group(1))] = (r["all"], r["groups"])
    return out, os.path.exists(f"{p}/DONE")
rows = []
print(f"{'model':<12}{'variant':<8}{'steps':>18}  {'best':>5} {'p@1':>5} {'p@16':>5}   B1   B2   B3   B4   B5  {'last p@1':>8}")
for run in RUNS:
    lr = re.search(r"_lr([\d.]+)_", run).group(1)
    name = f"{run}_sftlr{float(lr):g}"
    for v, d in (("old", "chess_big_bos/sft16_eval"), ("inj", "chess_cot410_inj/sft_eval"), ("noinj", "chess_cot410_noinj/sft_eval")):
        c, done = curve(d, name)
        c = {s: x for s, x in c.items() if s > 0}
        if not c:
            print(f"{'_'.join(run.split('_')[:2]):<12}{v:<8}{'(none yet)':>18}"); continue
        best = max(c, key=lambda s: c[s][0]["pass@1"])
        a, g = c[best]
        last = max(c)
        bands = " ".join(f"{100*g[b]['pass@1']:4.0f}" for b in ("B1", "B2", "B3", "B4", "B5"))
        print(f"{'_'.join(run.split('_')[:2]):<12}{v:<8}{len(c):>3} ckpt last {last:>5}{'*' if done else ' '} {best:>5} {100*a['pass@1']:5.1f} {100*a['pass@16']:5.1f} {bands}  {100*c[last][0]['pass@1']:8.1f}")
        rows.append({"run": run, "variant": v, "best": best, "last": last, "done": done, "all": a, "groups": g,
                     "curve": {s: x[0]["pass@1"] for s, x in sorted(c.items())}})
json.dump(rows, open(f"{L}/summary.json", "w"), indent=1)
