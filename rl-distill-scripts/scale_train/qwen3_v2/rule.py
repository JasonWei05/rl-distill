"""Checkpoint rule for the paper (user 2026-12-02), used both for x32 evals of RL runs and for picking 4B OPD teachers.
For every group-16 seed-42 TIS run (4B mb64/256/1024, 1.7B mb128/512/2048; bands easy / medium / hard / extreme):
  steps START, 2*START, 4*START, ... (START = 100 for the smallest batch size, 200 for the middle and largest), up to the run's
  optimal checkpoint, plus the optimal checkpoint itself; optimal = highest validation (val300 x16 mean@16) among the 50-step grid
  checkpoints (ties -> earlier step). Validation is independent of the x32 samples, so the x32 scores are not selection-inflated."""
START = (100, 200, 200)   # by batch-size rank (small, middle, large)
MBS = {'4b': (64, 256, 1024), '1p7b': (128, 512, 2048)}


def optimal(val, grid=50):
    g = {s: v for s, v in val.items() if s > 0 and s % grid == 0}
    return max(sorted(g), key=lambda s: g[s])


def steps(val, rank):
    best = optimal(val)
    out, s = [], START[rank]
    while s <= best:
        out.append(s); s *= 2
    if best not in out:
        out.append(best)
    return out
