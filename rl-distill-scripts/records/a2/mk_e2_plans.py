"""mk_e2_plans.py: the 20m start matching again with twice the steps, as two passes over the SAME 1,024,000 traces
(user, 2027-01-01: "lets try double steps, just 2 epochs for the original start matching and our current start matching
just for 20M and compare results"). Each run is its 8,000-step run to the letter but for --steps 16000 --epochs 2 (the
cosine then spans 16,000 steps) and the name's _s16000_..._e2; evaluated as its 8,000-step run was.

  fkl_plans/chess-a2-fkl-e2.json     4 GPUs: the original 500-token 20m (fklt5 wd 0.1; 256 samples) and levels 1-3
  fkl_plans/chess-a2-fkl-e2-l4.json  1 GPU: level 4, after its 8,000-step pods

Needs a commit with fkl.py --epochs (2587a497). Writes nothing but the two plan files."""
import json, os
D = os.path.dirname(os.path.abspath(__file__))
BANDS = [f"data/chess_rl5_b{k}" for k in (1, 2, 3)]
STEPS = 16000


def job(name, traces, teacher, student, lr, n):
    run = name
    return {"run": run, "done": f"eval_n{n}.json", "inputs": [traces, teacher, student], "share": 1.0, "gpus": 1, "cmds": [
        ["fkl.py", "--traces", traces, "--teacher", teacher, "--student", student, "--lr", lr, "--min-lr-frac", "0.1", "--warmup", "100",
         "--weight-decay", "0.1", "--steps", str(STEPS), "--epochs", "2", "--batch", "128", "--chunk", "16", "--val-every", "100",
         "--val-at", "25", "50", "--save-every", "2000", "--out", run, "--wandb-project", "synth-chess-fkl", "--wandb-id", os.path.basename(run)],
        ["fkl_eval.py", "--run", run, "--step", str(STEPS), "--data", *BANDS, "--n", str(n), "--seed", "0", "--mem-gb", "48", "--out", f"{run}/eval_n{n}.json"]]}


def level(l):
    steps, lr = {1: (1250, "5.66e-3"), 2: (2500, "4e-3"), 3: (5000, "4e-3"), 4: (10000, "2.83e-3")}[l]
    base = lambda size: f"chess/bases/a2l{l}_{size}@{steps}"
    return job(f"runs/fkl_a2/a2l{l}_10m_to_20m_b128_s{STEPS}_lr{lr}_wd0.1_e2", f"fkl/traces_a2l{l}_10m_b1b2b3_1024k", base("10m"), base("20m"), lr, 64)


orig = job(f"runs/fkl_t5/fklt5_10m_to_20m_b128_s{STEPS}_lr4e-3_wd0.1_e2", "fkl/traces_t5_10m_b1b2b3_1024k",
           "chess/bases/cot320k4x2_10m@10000", "chess/bases/cot320k4x2_20m@10000", "4e-3", 256)
for tag, jobs in (("chess-a2-fkl-e2", [orig, level(1), level(2), level(3)]), ("chess-a2-fkl-e2-l4", [level(4)])):
    with open(f"{D}/fkl_plans/{tag}.json", "w") as f:
        json.dump({"data": [os.path.basename(d) for d in BANDS], "jobs": jobs}, f, indent=1)
    print(tag, len(jobs), "jobs")
