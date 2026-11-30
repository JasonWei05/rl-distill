"""On-policy distillation (fastrl --teacher: PG-k1, docs/RECIPES.md 3) of the 5B ladder's RL'd 100m and 50m into the 20m and
50m 5B bases (user, 2026-11-30): RL of the small model vs RL of a bigger model distilled into the small base, compared at
matched training FLOPs (the teacher's RL TFLOPs at its checkpoint + the distillation run's TFLOPs, which count the
teacher's forward).

Teachers (TEACHERS): in every 2x bin of training TFLOPs, the best checkpoint (validation pass@1 smoothed over three
validations) of the size's 5B runs, 9 for the 100m (the crashed 4096 @ 8e-5 run left out) and 8 for the 50m; each is a
validation's weights, runs/<DATA>/rls/<run>/ckpts/r<rollouts>. Pairs: 100m -> 20m, 100m -> 50m, 50m -> 20m.
Recipe as the math OPD runs (scale_train/launch_qwen3_onpolicy_distill.sh): one sample per prompt, one optimizer step per
batch (mb prompts = rollouts per update), no reward, 250 steps (user: as the math runs); the 10-update warmup then a
constant rate; validation on the RL runs' 300 puzzles x 32 samples every 10 steps (and at step 0), every validation's weights
kept; fastrl --fast on a full GPU. mb 32 and mb 128 for every pair (user), at rates on one RL band diagonal (lr ~ sqrt mb): mb 128 at 2x the student's
standard RL rate (the math rule: OPD 2e-6 vs RL 1e-6), mb 32 at 1x (20m 8e-5, 50m 5.66e-5: the lower rate of each
5B pair, never crashed). Gate: the RL gate plus the teacher tests of test_fastrl.py and test_chess.py.

    python plans/opd_plan.py /tmp/synth/plans_opd   # -> opd-<pod>.json, one run per one-GPU pod
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plans.rl_scale_plan import DATA, GATE_WU, MICRO, MID_MICRO, WU, f_base  # noqa: E402

OPD_STEPS, VAL_EVERY = 250, 10  # optimizer steps per run (one per batch) and steps between validations, as the math OPD runs
MBS = (32, 128)
STUDENT_LR = {"20m": 8e-5, "50m": 5.66e-5}  # the students' standard RL rates (5B ladder)
OPD_LR = {("20m", 32): 8e-5, ("20m", 128): 1.6e-4, ("50m", 32): 5.66e-5, ("50m", 128): 1.13e-4}  # 1x at mb 32, 2x at mb 128 (grid values)
STUDENT_MICRO = {"20m": MICRO, "50m": MID_MICRO}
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


def opd_job(tsize, run, rollouts, ssize, mb):
    name, teacher, lr = opd_name(tsize, run, rollouts, ssize, mb), teacher_dir(run, rollouts), OPD_LR[(ssize, mb)]
    out = f"runs/{DATA}/opd/{name}"
    return {"run": out, "done": "COMPLETE.json", "inputs": [f_base(ssize), teacher], "share": 1.0, "gpus": 1, "cmds": [*GATE_OPD, [
        "fastrl.py", "--base", f_base(ssize), "--teacher", teacher, "--data", f"data/{DATA}", "--out", out, "--batch", str(mb),
        "--minibatches", "1", "--n", "1", "--micro", str(STUDENT_MICRO[ssize]), "--lr", f"{lr:g}", "--seed", "0",
        "--steps", str(OPD_STEPS), "--val-rollouts", str(VAL_EVERY * mb), "--val-n", "32", "--save-val-ckpts",
        "--warmup-updates", str(WU), "--patience", "1000000", "--collapse", "0.5", "--fast", "--decode-mem-gb", "60",
        "--wandb-project", "synth-chess-opd", "--wandb-id", name]]}


def opd_plans():
    """pod -> plan: every (teacher checkpoint, student, mb), one run per one-GPU pod."""
    jobs = [opd_job(t, run, r, s, mb) for t, ts in TEACHERS.items() for run, r, _, _ in ts for s in STUDENTS[t] for mb in MBS]
    return {f"d{i}": {"data": [DATA], "jobs": [j]} for i, j in enumerate(jobs)}


if __name__ == "__main__":
    os.makedirs(sys.argv[1], exist_ok=True)
    for pod, plan in opd_plans().items():
        json.dump(plan, open(f"{sys.argv[1]}/opd-{pod}.json", "w"), indent=1)
    print(len(opd_plans()), "plans in", sys.argv[1])
