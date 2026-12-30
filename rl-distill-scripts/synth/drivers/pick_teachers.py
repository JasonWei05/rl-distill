"""The teacher rule of the on-policy distillation experiments: which checkpoints of an RL ladder are distilled. For one
model size, from the validation records (best.json) of the size's ladder runs:

  BASE     the size's starting model, no RL; its score is the mean of the runs' step-0 validations
  first    the first saved checkpoint, 4,096 rollouts, of the run with the best raw validation there
  per bin  in every 2x bin of RL TFLOPs (the bins end at 1e4 x 2^k; sqrt(2) bins for the three-seed ladders), the checkpoint with the best validation pass@1
           smoothed over three validations; a run's last validation counts once the run is complete (it needs its next
           one); 4,096-rollout checkpoints are left to `first`

A pick is final when no run of the size can still change it: BASE always; `first` once every run that validates at
4,096 rollouts (at most 64 prompts per update) has validated at 8,192 or is complete; a bin once every run has validated
past the bin's end or is complete. "Every run" is every planned run, from the ladder's launch ledger: a run that is still
queued has no record yet and holds every bin open (counting only the runs with a record would call a bin final that a
run starting later can still beat). drivers/opd_waves.py launches the distillations of the final picks.

As a script: one size's picks of a ladder, the B1 distillation's way (plans/opd_plan.py: node2_plan reads the list).

    python drivers/pick_teachers.py 200m --runs ledgers/fiveb/runs.json --rls CACHE/chess_rlb_b1full/rls [--out teachers_200m.json]

--runs is the ladder's launch ledger ({"runs": [{"run", "size"}]}: pack_ladder.py's, or ledgers/fiveb/runs.json), --rls
a local copy of the ladder's S3 run dirs (runs/<data>/rls/<run>/{best.json, COMPLETE.json}; under CACHE, the pages'
mirror, reports/curves.py). It prints the picks; --out writes them as [[run | "BASE", rollouts, RL TFLOPs, score]] and refuses
while a pick is not final.

The 200m's B1 picks made this way are ledgers/opd/teachers_200m.json (ledgers/README.md); the 50m's and 100m's B1
teachers are written out in plans/opd_plan.py (TEACHERS, EARLY_TEACHERS).
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from files import read_json, write_json  # noqa: E402
from reports import curves  # noqa: E402

FIRST = 4096  # rollouts of the first saved checkpoint
SEED_BIN = 2 ** 0.5  # the three-seed ladders' TFLOPs bins: two per doubling (user 2026-12-30), so twice the teachers


def picks(planned, root, first=FIRST, low=1e4, seeds=None):
    """[(run | "BASE", rollouts, RL TFLOPs, score, final)] of one teacher size, [] before its first validation. planned:
    the names of every planned run of the size; root: the dir of their run dirs. first, low: the rollouts of the first
    checkpoint and the end of the first TFLOPs bin (the rounded-law ladders start earlier: rl_scale_plan.RND_FIRST,
    RND_LOW). seeds (the three-seed ladders, drivers/t5_seeds.py; user 2026-12-29): planned are the cells' seed-0 runs,
    a cell's record is its mean over these seeds (curves.seed_mean: it has none until every seed has validated, and is
    complete when every seed is), and a pick is the checkpoint of the cell's middle seed at the picked step; their bins
    are SEED_BIN wide, not 2x (every 2x bin end is still a bin end)."""
    pts, firsts, base, reach, early = [], [], [], [], []
    for name in sorted(planned):
        prompts, n = map(int, re.search(r"_b(\d+)x4_n(\d+)_", name).groups())
        per = 4 * prompts * n  # rollouts per step: 4 updates of <prompts> prompts x <n> samples
        b, done = curves.best(root, name), curves.done(root, name)
        if seeds:
            b, done = curves.seed_mean(root, name, seeds), all(curves.done(root, curves.seeded(name, s)) for s in seeds)
        if not b:  # queued, or running and not validated yet: holds every bin open
            reach.append(0.0)
            early.append((per, 0))
            continue
        tf, h = dict(map(tuple, b.get("tflops", []))), b["history"]
        base.append(100 * h[0][1])
        reach.append(float("inf") if done else max([tf[st] for st, _ in h if st in tf] or [0.0]))
        early.append((per, float("inf") if done else max(st for st, _ in h) * per))
        for i, (st, sm) in enumerate(curves.smoothed(h)):
            if st in tf and st > 0 and (i + 1 < len(h) or done):
                run = b["middle"][st] if seeds else name
                pts.append((tf[st], sm, st * per, run))
                if st * per == first:
                    firsts.append((100 * h[i][1], tf[st], run))
    if not base:
        return []
    out = [("BASE", 0, 0.0, round(sum(base) / len(base), 1), True)]
    if firsts:
        score, t, name = max(firsts)
        out.append((name, first, round(t, 1), round(score, 1), all(r >= 2 * first for per, r in early if per <= first)))
    k, step = (-1, SEED_BIN) if seeds else (0, 2)  # the first bin starts at low / 2 either way
    while pts and low * step ** (k - 1) < max(q[0] for q in pts):
        start, end = low * step ** (k - 1), low * step ** k
        inside = [q for q in pts if start < q[0] <= end and q[2] != first]
        if inside:
            t, sm, r, name = max(inside, key=lambda q: q[1])
            if (name, r) not in [(q[0], q[1]) for q in out]:
                out.append((name, r, round(t, 1), round(sm, 1), min(reach) >= end))
        k += 1
    return out


def show(size, table):
    for run, r, tf, score, final in table:
        print(f"  {size} {'FINAL' if final else 'open '} {run[-28:]:28s} r{r:<8d} {tf:>10.0f} TF  {score:.1f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("size", help="the teacher size: 50m, 100m, 200m")
    ap.add_argument("--runs", required=True, help="the RL ladder's launch ledger")
    ap.add_argument("--rls", required=True, help="the dir of the ladder's run dirs")
    ap.add_argument("--out", help="write the picks here once all are final")
    a = ap.parse_args(argv)
    table = picks([r["run"] for r in read_json(a.runs)["runs"] if r["size"] == a.size], a.rls)
    show(a.size, table)
    if a.out:
        if not table or not all(final for *_, final in table):
            sys.exit(f"the {a.size}'s picks are not final: {a.out} not written")
        write_json(a.out, [list(pick[:4]) for pick in table])
        print(f"{len(table)} teachers -> {a.out}")


if __name__ == "__main__":
    main()
