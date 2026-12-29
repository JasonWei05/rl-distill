"""Pod plans of the out-of-distribution evaluation (ood_eval.py) of reports/ood_points.py's checkpoints: the distinct
checkpoints of each model size in path order, PER[size] to a job (jobs of like duration: a larger model samples
slower), one job on one GPU a pod; every job evaluates on the three 500-token bands' validation puzzles with 32
samples a puzzle (--n: another count). Results: runs/ood/<name>/<size>_j<k>/<checkpoint path with __>.json.

    python plans/ood_plan.py --points points.json --name t5 --out DIR      # DIR/chess-ood-<name>-<size>-j<k>.json
"""
import argparse
import json
import os

PER = {"10m": 110, "20m": 90, "50m": 55, "100m": 40}
DATA = ("chess_rl5_b1", "chess_rl5_b2", "chess_rl5_b3")
N = 32


def plans(points, name, n=N, per_pass=None):
    """{pod tag: plan}; n samples a puzzle."""
    out = {}
    for size, per in PER.items():
        ckpts = sorted({p["ckpt"] for p in points if p["size"] == size})
        for k in range(0, len(ckpts), per):
            run = f"runs/ood/{name}/{size}_j{k // per:02d}"
            part = ckpts[k:k + per]
            out[f"chess-ood-{name}-{size}-j{k // per:02d}"] = {"data": list(DATA), "jobs": [{
                "run": run, "done": "COMPLETE.json", "inputs": part, "share": 1.0, "gpus": 1,
                "cmds": [["ood_eval.py", "--ckpt", *part, "--data", *[f"data/{d}" for d in DATA], "--n", str(n), *(["--per-pass", str(per_pass)] if per_pass else []), "--out", run]]}]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=N, help="samples a puzzle")
    ap.add_argument("--per-pass", type=int, help="ood_eval.py --per-pass")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    made = plans(json.load(open(a.points)), a.name, a.n, a.per_pass)
    for tag, plan in made.items():
        with open(os.path.join(a.out, f"{tag}.json"), "w") as f:
            json.dump(plan, f)
    print(len(made), "pods,", sum(len(p["jobs"][0]["inputs"]) for p in made.values()), "checkpoints")


if __name__ == "__main__":
    main()
