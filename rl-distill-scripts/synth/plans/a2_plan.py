"""plans/a2_plan.py <out dir> <level> ...: the pretraining of the "approach 2" starting models (user 2026-12-31).

Four sizes (10m, 20m, 50m, 100m), each pretrained at the same four token counts (LEVELS: 1.151B, 5.754B, 28.77B and
115.1B, the 10m's 100, 500, 2,500 and 10,000 tokens per non-embedding parameter), so that the data are equal across
the sizes at a level and not the tokens per parameter. Every run at its standard step and rate (pt_tpp_plan.standard:
the law continued in the compute and rounded), seed 0, in the shuffled Lichess 2022 corpus with chess_l22s's recipe
(context 1024, warmup over 5% of the steps, cosine to 10% of the peak, weight decay 0.1). The 10m at level 2 is the run
of pt_tpp_plan's round 23 (runs/chess_l22s_b128/pretrain/10m_5.754B_lr0.002_s0) and is not run again.

Configs (CONFIGS: level -> rows -> config): levels 1 to 3 read at most the corpus's first 28.77B tokens, in
configs/chess_l22x*.yaml (its first 5 or 100 parts); level 4 reads past the corpus's 105.8B tokens and has configs of
its own, of the corpus with the games added for it. GPUS: the runs on more than one GPU (data parallel), each a pod of its
own (<out dir>/pt-a2-<size>-l<level>.json); the one-GPU runs of the levels given are spread over ONE_GPU_PODS pods
(<out dir>/pt-a2-<levels>-<i>.json), the longest first, each to the pod with the least time so far, a pod's runs shortest
first. A job is pt_tpp_plan's: pretrain.py, export.py of the last checkpoint (<run>/hf), pretrain_eval.py (NOCOT.json).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from plans import pt_tpp_plan as T  # noqa: E402

LEVELS = {1: 1.151e9, 2: 5.754e9, 3: 28.77e9, 4: 115.1e9}
SIZES = ("10m", "20m", "50m", "100m")
DONE = {("10m", 2): "runs/chess_l22s_b128/pretrain/10m_5.754B_lr0.002_s0"}  # pt_tpp_plan's round 23
CONFIGS = {**{level: {64: "chess_l22x_b64", 128: "chess_l22x_b128", 256: "chess_l22x_b256", 512: "chess_l22x"} for level in (1, 2, 3)},
           4: {256: "chess_l22x4_b256", 512: "chess_l22x4"}}
GPUS = {("100m", 2): 2, ("50m", 3): 2, ("100m", 3): 4, ("50m", 4): 4, ("100m", 4): 8}  # the others: one GPU
ONE_GPU_PODS = 4
PER_GPU = {"10m": 2.33e6, "20m": 1.70e6, "50m": 0.62e6, "100m": 0.365e6}  # tokens a second a GPU (round 23, measured)


def recipe(size, level):
    """(config, peak rate) of a size's run at a level."""
    rows, lr = T.standard(size, LEVELS[level])
    return CONFIGS[level][rows], lr


def run(size, level):
    """The run's dir under the study's root."""
    cfg, lr = recipe(size, level)
    return DONE.get((size, level)) or f"runs/{cfg}/pretrain/{T.run_name(size, LEVELS[level], lr, 0)}"


def job(size, level):
    cfg, lr = recipe(size, level)
    j = T.job(size, lr, 0, cfg, LEVELS[level] / T.parameters(size)[1])
    assert j["run"] == run(size, level), j["run"]
    return {**j, "gpus": GPUS.get((size, level), 1)}


def hours(size, level):
    return LEVELS[level] / PER_GPU[size] / GPUS.get((size, level), 1) / 3600


def pods(levels):
    """pod -> its (size, level) runs."""
    todo = [(size, level) for level in levels for size in SIZES if (size, level) not in DONE]
    out = {f"pt-a2-{size}-l{level}": [(size, level)] for size, level in todo if (size, level) in GPUS}
    single = [[] for _ in range(ONE_GPU_PODS)]
    for r in sorted((r for r in todo if r not in GPUS), key=lambda r: -hours(*r)):
        min(single, key=lambda p: sum(hours(*q) for q in p)).append(r)
    name = "l" + "".join(map(str, levels))
    return {**out, **{f"pt-a2-{name}-{i}": sorted(p, key=lambda r: hours(*r)) for i, p in enumerate(single) if p}}


def plans(levels):
    """pod -> its plan."""
    return {pod: {"data": [*sorted({recipe(*r)[0] for r in rs}), T.PUZZLES], "jobs": [job(*r) for r in rs]} for pod, rs in pods(levels).items()}


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    levels = sorted(int(x) for x in sys.argv[2:])
    for (pod, p), rs in zip(plans(levels).items(), pods(levels).values()):
        with open(os.path.join(sys.argv[1], f"{pod}.json"), "w") as f:
            json.dump(p, f, indent=1)
        print(f"{pod}: {max(j['gpus'] for j in p['jobs'])} GPUs, {len(rs)} runs, ~{sum(hours(*r) for r in rs):.1f} h: "
              + " ".join(os.path.basename(run(*r)) + "@" + recipe(*r)[0] for r in rs))
