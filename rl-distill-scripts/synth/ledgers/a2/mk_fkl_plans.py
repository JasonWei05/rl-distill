"""mk_fkl_plans.py <level>: start matching of one level of the approach-2 starting models, the weight-decay 0.1 recipe
of figs/t5_fkl/mk_plans_wd.py: the level's fine-tuned 10m distilled with the full-vocabulary forward KL into the
level's fine-tuned 20m, 50m and 100m on 1,024,000 fresh traces of that 10m, 8,000 steps of 128, 100 warmup steps,
cosine to 10%, weight decay 0.1, rate = 2x the student's pretraining rate.

  fkl_plans/chess-a2-fkl-l<level>-a.json  4 GPUs: the traces, then fkl_eval.py of the four fine-tuned models as they are
                                          (64 samples of each band's 300 validation puzzles: pass@1..64)
  fkl_plans/chess-a2-fkl-l<level>-b.json  3 GPUs, after the traces' meta.json is on S3: per student fkl.py, then
                                          fkl_eval.py of its step-8,000 weights

Models: chess/bases/a2l<level>_<size>@<steps> (export_sft.sh). Writes nothing but the two plan files."""
import json, os, sys
D = os.path.dirname(os.path.abspath(__file__))
level = int(sys.argv[1])
SFT_STEPS = {1: 1250, 2: 2500, 3: 5000, 4: 10000}[level]
BANDS = [f"data/chess_rl5_b{k}" for k in (1, 2, 3)]
BASE = lambda size: f"chess/bases/a2l{level}_{size}@{SFT_STEPS}"
TRACES = f"fkl/traces_a2l{level}_10m_b1b2b3_1024k"
N, STEPS, BATCH, WARMUP, FLOOR, SAVE, WD = 64, 8000, 128, 100, 0.1, 1000, "0.1"
DOUBLE = {"0.00283": "5.66e-3", "0.002": "4e-3", "0.00141": "2.83e-3"}  # 2x, on the sqrt-2 ladder
PRETRAIN = {l.split()[2].split("_")[0]: l.split()[2].split("_lr")[1].split("_")[0] for l in open(f"{D}/BASES") if l.split()[0] == str(level)}
LR = {s: DOUBLE[PRETRAIN[s]] for s in ("20m", "50m", "100m")}
CHUNK = {"20m": 16, "50m": 16, "100m": 8}
ev = lambda model, out: ["fkl_eval.py", *model, "--data", *BANDS, "--n", str(N), "--seed", "0", "--mem-gb", "48", "--out", out]

a = [{"run": TRACES, "done": "meta.json", "inputs": [BASE("10m")], "share": 1.0, "gpus": 4, "cmds": [[
    "fkl_traces.py", "--teacher", BASE("10m"), "--data", *BANDS, "--n-train", str(STEPS * BATCH), "--seed", "2", "--gpus", "4",
    "--mem-gb", "48", "--out", TRACES]]}]
for size in ("100m", "50m", "20m", "10m"):
    run = f"fkl/evals_a2/l{level}_{size}"
    a.append({"run": run, "done": f"eval_n{N}.json", "inputs": [BASE(size)], "share": 1.0, "gpus": 1, "cmds": [ev(["--model", BASE(size)], f"{run}/eval_n{N}.json")]})
b = []
for size in ("100m", "50m", "20m"):
    name = f"a2l{level}_10m_to_{size}_b{BATCH}_s{STEPS}_lr{LR[size]}_wd{WD}"
    run = f"runs/fkl_a2/{name}"
    b.append({"run": run, "done": f"eval_n{N}.json", "inputs": [TRACES, BASE("10m"), BASE(size)], "share": 1.0, "gpus": 1, "cmds": [
        ["fkl.py", "--traces", TRACES, "--teacher", BASE("10m"), "--student", BASE(size), "--lr", LR[size], "--min-lr-frac", str(FLOOR),
         "--warmup", str(WARMUP), "--weight-decay", WD, "--steps", str(STEPS), "--batch", str(BATCH), "--chunk", str(CHUNK[size]), "--val-every", "100",
         "--val-at", "25", "50", "--save-every", str(SAVE), "--out", run, "--wandb-project", "synth-chess-fkl", "--wandb-id", name],
        ev(["--run", run, "--step", str(STEPS)], f"{run}/eval_n{N}.json")]})
for tag, jobs in ((f"chess-a2-fkl-l{level}-a", a), (f"chess-a2-fkl-l{level}-b", b)):
    with open(f"{D}/fkl_plans/{tag}.json", "w") as f:
        json.dump({"data": [os.path.basename(d) for d in BANDS], "jobs": jobs}, f, indent=1)
    print(tag, len(jobs), "jobs", LR if tag.endswith("b") else "")
