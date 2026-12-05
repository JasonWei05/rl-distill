"""On-policy distillation (fastrl --teacher: PG-k1, docs/RECIPES.md 3) of the 5B ladder's RL'd 100m and 50m into the 20m and
50m 5B bases: RL of the small model vs RL of a bigger model distilled into the small base, compared at
matched training FLOPs (the teacher's RL TFLOPs at its checkpoint + the distillation run's TFLOPs, which count the
teacher's forward).

Teachers (TEACHERS): in every 2x bin of training TFLOPs, the best checkpoint (validation pass@1 smoothed over three
validations) of the size's 5B runs, 9 for the 100m (the crashed 4096 @ 8e-5 run left out) and 8 for the 50m; each is a
validation's weights, runs/<DATA>/rls/<run>/ckpts/r<rollouts>. Pairs: 100m -> 20m, 100m -> 50m, 50m -> 20m.
Recipe as the math OPD runs (scale_train/launch_qwen3_onpolicy_distill.sh): one sample per prompt, one optimizer step per
batch (mb prompts = rollouts per update), no reward, 250 steps (as the math runs); the 10-update warmup then a
constant rate; validation on the RL runs' 300 puzzles x 32 samples every 25 steps (and at step 0), every validation's weights
kept; fastrl --fast. mb 32 and mb 128 for every pair, both at 2x the student's standard RL rate (OPD_LR; the math rule:
OPD 2e-6 vs RL 1e-6; the RL rates, STUDENT_LR, are the lower rate of each 5B pair, never crashed). Gate: the RL gate
plus the teacher tests of test_fastrl.py and test_chess.py.

    python plans/opd_plan.py /tmp/synth/plans_opd        # -> opd-<pod>.json, one run per one-GPU pod (opd_plans)
    python plans/opd_plan.py /tmp/synth/plans_opd node   # -> opd-node.json, every run on one 8-GPU pod (node_plan)
node1_plan and node2_plan (earlier teachers, longer distillation, the 200m teacher) are called from Python.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plans.rl_scale_plan import BIG_MICRO, DATA, GATE_WU, MICRO, MID_MICRO, WU, f_base  # noqa: E402

OPD_STEPS, VAL_EVERY = 250, 25  # optimizer steps per run (one per batch, as the math OPD runs); steps between validations
PER_GPU, NODE_GPUS, KV_GB = 6, 8, 7  # the packed node: runs per GPU (~13 GB each), GPUs, each run's sampler KV budget
NODE_MICRO = {"20m": 16, "50m": 8, "100m": 8}  # rows per micro-batch on the shared GPU (two 50m RL runs per GPU OOMed at 32 rows); the update
#                                     does not depend on it
MBS = (32, 128)
STUDENT_LR = {"20m": 8e-5, "50m": 5.66e-5}  # the students' standard RL rates (5B ladder)
OPD_LR = {"20m": 1.6e-4, "50m": 1.13e-4, "100m": 1.13e-4}  # 2x the student's RL rate, one rate for mb 32 and 128 (as the math runs)
STUDENT_MICRO = {"20m": MICRO, "50m": MID_MICRO, "100m": BIG_MICRO}
STUDENTS = {"100m": ("20m", "50m"), "50m": ("20m",)}
GATE_OPD = [GATE_WU[:-1] + [GATE_WU[-1] + " or teacher or opd"], ["tests/run.py", "-q", "-x", "test_chess.py", "-k", "teacher"]]
# teacher size: (teacher run, validation rollouts, teacher TFLOPs there, smoothed pass@1), one per 2x TFLOPs bin
TEACHERS = {
    "100m": [("100m_5B_noinj_b2x4_n16_lr8e-05_lv", 6144, 8.78e3, 80.8), ("100m_5B_noinj_b2x4_n16_lr8e-05_lv", 14336, 1.87e4, 82.2),
             ("100m_5B_noinj_b4x4_n16_lr8e-05_lv", 28672, 4.0e4, 84.4), ("100m_5B_noinj_b8x4_n16_lr5.66e-05_lv", 57344, 7.26e4, 86.3),
             ("100m_5B_noinj_b16x4_n16_lr8e-05_lv", 131072, 1.5e5, 88.8), ("100m_5B_noinj_b16x4_n16_lr8e-05_lv", 229376, 2.35e5, 89.1),
             ("100m_5B_noinj_b16x4_n16_lr8e-05_lv", 458752, 4.35e5, 90.4), ("100m_5B_noinj_b64x4_n16_lr8e-05_lv", 1572864, 1.23e6, 91.4),
             ("100m_5B_noinj_b128x4_n16_lr5.66e-05_lv", 2097152, 1.8e6, 91.8)],
    "50m": [("50m_5B_noinj_b4x4_n16_lr8e-05_lv", 12288, 9.75e3, 78.7), ("50m_5B_noinj_b4x4_n16_lr8e-05_lv", 24576, 1.79e4, 80.0),
            ("50m_5B_noinj_b8x4_n16_lr8e-05_lv", 57344, 3.91e4, 82.5), ("50m_5B_noinj_b8x4_n16_lr5.66e-05_lv", 98304, 7.12e4, 84.0),
            ("50m_5B_noinj_b8x4_n16_lr5.66e-05_lv", 229376, 1.45e5, 85.3), ("50m_5B_noinj_b32x4_n16_lr5.66e-05_lv", 524288, 3.04e5, 87.7),
            ("50m_5B_noinj_b128x4_n16_lr8e-05_lv", 1048576, 5.62e5, 89.2), ("50m_5B_noinj_b32x4_n16_lr5.66e-05_lv", 2097152, 9.41e5, 90.8)],
}


def teacher_dir(run, rollouts):
    return f"runs/{DATA}/rls/{run}/ckpts/r{rollouts:08d}"


def opd_name(tsize, run, rollouts, ssize, mb):
    cell = run.split("_noinj_")[1].replace("_n16_", "_").replace("_lv", "")
    return f"opd_{tsize}5B_{cell}_r{rollouts:08d}_to_{ssize}5B_mb{mb}"


def opd_job(tsize, run, rollouts, ssize, mb, gate=True, share=1.0, kv=60, micro=None):
    name, teacher, lr = opd_name(tsize, run, rollouts, ssize, mb), teacher_dir(run, rollouts), OPD_LR[ssize]
    out = f"runs/{DATA}/opd/{name}"
    return {"run": out, "done": "COMPLETE.json", "inputs": [f_base(ssize), teacher], "share": share, "gpus": 1, "cmds": [*(GATE_OPD if gate else []), [
        "fastrl.py", "--base", f_base(ssize), "--teacher", teacher, "--data", f"data/{DATA}", "--out", out, "--batch", str(mb),
        "--minibatches", "1", "--n", "1", "--micro", str(micro or STUDENT_MICRO[ssize]), "--lr", f"{lr:g}", "--seed", "0",
        "--steps", str(OPD_STEPS), "--val-rollouts", str(VAL_EVERY * mb), "--val-n", "32", "--save-val-ckpts",
        "--warmup-updates", str(WU), "--patience", "1000000", "--collapse", "0.5", "--fast", "--decode-mem-gb", str(kv),
        "--wandb-project", "synth-chess-opd", "--wandb-id", name]]}


def opd_plans():
    """pod -> plan: every (teacher checkpoint, student, mb), one run per one-GPU pod."""
    jobs = [opd_job(t, run, r, s, mb) for t, ts in TEACHERS.items() for run, r, _, _ in ts for s in STUDENTS[t] for mb in MBS]
    return {f"d{i}": {"data": [DATA], "jobs": [j]} for i, j in enumerate(jobs)}


PARAMS = {"20m": 20.5, "50m": 47.2, "100m": 101.5, "200m": 203.0}


def cost(tsize, ssize, mb):
    """Relative work of a run: validation sampling (forward only) plus training (sampling, update, teacher forward)."""
    s, t = PARAMS[ssize], PARAMS[tsize]
    vals = OPD_STEPS // VAL_EVERY + 1
    return s * vals * 9600 / 3 + OPD_STEPS * mb * (s * 4 / 3 + t / 3)


def node_plan():
    """One NODE_GPUS-GPU pod running every run, PER_GPU at a time on a GPU (share 1 / PER_GPU, a KV_GB sampler budget,
    NODE_MICRO micro-batches). pack.py places jobs in plan order on the fullest GPU with room, so the NODE_GPUS x PER_GPU
    heaviest runs are dealt into one group per GPU with about equal work (heaviest first, each to the lightest group with
    room) and listed group by group; the lightest runs follow and take the first slots that free. Only the first job runs
    the gate (the RL tests plus the teacher tests)."""
    runs = sorted(((t, run, r, s, mb) for t, ts in TEACHERS.items() for run, r, _, _ in ts for s in STUDENTS[t] for mb in MBS),
                  key=lambda x: -cost(x[0], x[3], x[4]))
    first, rest = runs[:NODE_GPUS * PER_GPU], runs[NODE_GPUS * PER_GPU:]
    groups, load = [[] for _ in range(NODE_GPUS)], [0.0] * NODE_GPUS
    for x in first:
        g = min((i for i in range(NODE_GPUS) if len(groups[i]) < PER_GPU), key=lambda i: load[i])
        groups[g].append(x)
        load[g] += cost(x[0], x[3], x[4])
    order = [x for grp in groups for x in grp] + rest
    kw = dict(share=1 / PER_GPU, kv=KV_GB)
    jobs = [opd_job(*x, gate=i == 0, micro=NODE_MICRO[x[3]], **kw) for i, x in enumerate(order)]
    return {"data": [DATA], "jobs": jobs}, load


# --- node 1: earlier teachers and longer distillation, one 4-GPU dedicated pod ---
# Earlier teachers: each teacher size's 5B base itself (no RL: 0 RL TFLOPs) and its first saved RL checkpoint (4,096
# rollouts, the best raw validation there), into the same students at mb 32 and 128, the node-0 recipe.
EARLY_TEACHERS = {"100m": [("BASE", 0, 0.0, 73.1), ("100m_5B_noinj_b2x4_n16_lr8e-05_lv", 4096, 5.92e3, 79.8)],
                  "50m": [("BASE", 0, 0.0, 67.7), ("50m_5B_noinj_b4x4_n16_lr8e-05_lv", 4096, 3.56e3, 73.3)]}
# Longer distillation: the four cheapest node-0 teachers into the 20m at mb 128 continued from step 250 to EXT_STEPS (the
# same run dirs and W&B ids; their COMPLETE.json moved aside to COMPLETE_250.json first), validated every EXT_VAL_EVERY
# steps past 250.
EXT_STEPS, EXT_VAL_EVERY = 2000, 125
EXT = [("100m", "100m_5B_noinj_b2x4_n16_lr8e-05_lv", 6144), ("100m", "100m_5B_noinj_b2x4_n16_lr8e-05_lv", 14336),
       ("50m", "50m_5B_noinj_b4x4_n16_lr8e-05_lv", 12288), ("50m", "50m_5B_noinj_b4x4_n16_lr8e-05_lv", 24576)]


def early_job(tsize, run, rollouts, ssize, mb, share, kv, micro):
    """opd_job with a base teacher (run == "BASE": the teacher size's 5B base, chess/bases/...) or an RL checkpoint."""
    if run != "BASE":
        return opd_job(tsize, run, rollouts, ssize, mb, gate=False, share=share, kv=kv, micro=micro)
    j = opd_job(tsize, "100m_5B_noinj_b2x4_n16_lr8e-05_lv", 4096, ssize, mb, gate=False, share=share, kv=kv, micro=micro)
    name = f"opd_{tsize}5B_base_to_{ssize}5B_mb{mb}"
    c = j["cmds"][-1]
    c[c.index("--teacher") + 1] = f_base(tsize)
    c[c.index("--out") + 1] = f"runs/{DATA}/opd/{name}"
    c[c.index("--wandb-id") + 1] = name
    return {**j, "run": f"runs/{DATA}/opd/{name}", "inputs": [f_base(ssize), f_base(tsize)]}


def ext_job(tsize, run, rollouts, share, kv, micro):
    j = opd_job(tsize, run, rollouts, "20m", 128, gate=False, share=share, kv=kv, micro=micro)
    c = j["cmds"][-1]
    c[c.index("--steps") + 1] = str(EXT_STEPS)
    c[c.index("--val-rollouts") + 1] = str(EXT_VAL_EVERY * 128)
    return j


def node1_plan(gpus=4):
    """The 12 earlier-teacher runs and the 4 extensions on one gpus-GPU pod, 4 runs per GPU (share 0.25, a 10 GB KV
    budget): each GPU starts one extension (the long runs) and three short runs, so the long ones run in parallel."""
    kv, share = 10, 0.25
    shorts = [early_job(t, run, r, s, mb, share, kv, NODE_MICRO[s]) for t, ts in EARLY_TEACHERS.items() for run, r, _, _ in ts
              for s in STUDENTS[t] for mb in MBS]
    shorts.sort(key=lambda j: -int(j["cmds"][-1][j["cmds"][-1].index("--batch") + 1]) * (2 if "_to_50m" in j["run"] else 1))
    exts = [ext_job(t, run, r, share, kv, NODE_MICRO["20m"]) for t, run, r in EXT]
    per = len(shorts) // gpus
    jobs = [j for g in range(gpus) for j in [exts[g]] + shorts[g::gpus][:per]] + shorts[gpus * per:]
    return {"data": [DATA], "jobs": jobs}


# --- node 2: the 200m teacher into every smaller student ---
# Teachers: teachers_json, a list of [run or "BASE", rollouts, RL TFLOPs, smoothed pass@1] (the 200m's base, its first saved
# checkpoint and the best checkpoint in every 2x bin of RL TFLOPs; picked from the finished 200m 5B RL runs) into the 20m,
# 50m and 100m 5B bases at mb 32 and 128, the node-0 recipe (100m student: 2x its RL rate 5.66e-5). One 8-GPU dedicated
# pod, 6 runs per GPU balanced by estimated work; no test gate (the code had run 60+ distillation runs).
def node2_plan(teachers_json, tsize="200m", students=("20m", "50m", "100m"), gpus=8, per_gpu=6, kv=7):
    teachers = json.load(open(teachers_json))
    runs = [(run, r, s, mb) for run, r, _, _ in teachers for s in students for mb in MBS]
    runs.sort(key=lambda x: -cost(tsize, x[2], x[3]))
    first, rest = runs[:gpus * per_gpu], runs[gpus * per_gpu:]
    groups, load = [[] for _ in range(gpus)], [0.0] * gpus
    for x in first:
        g = min((i for i in range(gpus) if len(groups[i]) < per_gpu), key=lambda i: load[i])
        groups[g].append(x)
        load[g] += cost(tsize, x[2], x[3])
    order = [x for grp in groups for x in grp] + rest
    jobs = [early_job(tsize, run, r, s, mb, 1 / per_gpu, kv, NODE_MICRO[s]) for run, r, s, mb in order]
    return {"data": [DATA], "jobs": jobs}, load


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):  # no out dir, or --help
        sys.exit(__doc__)
    if len(sys.argv) > 2 and sys.argv[2] == "node":
        plan, load = node_plan()
        json.dump(plan, open(f"{sys.argv[1]}/opd-node.json", "w"), indent=1)
        print(len(plan["jobs"]), "runs on one node; per-GPU work (relative):", [round(x / max(load), 2) for x in load])
    else:
        os.makedirs(sys.argv[1], exist_ok=True)
        for pod, plan in opd_plans().items():
            json.dump(plan, open(f"{sys.argv[1]}/opd-{pod}.json", "w"), indent=1)
        print(len(opd_plans()), "plans in", sys.argv[1])
