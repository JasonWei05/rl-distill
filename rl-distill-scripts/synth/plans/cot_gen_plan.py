"""plans/cot_gen_plan.py <out dir> <model> <set> [pods]: search traces sampled from a pretrained model (datagen/cot_gen.py gen).

<model> is a run under chess/bases_pt/ (an exported pretraining run); the puzzles are those of the first trace set,
chess/cot410/in/puzzles.json (cot_gen.py select: 10k SFT-pool puzzles from each of B1-B4, and the 937 held-out puzzles).
SHARDS = 16 shards of them, one GPU each, over `pods` four-GPU pods (default 4: every shard at once), as
<out dir>/cotgen-<set>-<i>.json. A shard's rows go to chess/<set>/gen/shard-<k>/gen.jsonl; then on the devbox
`datagen/cot_gen.py assemble --gen <chess/<set>/gen> --out /tmp/jw_chess/traces/<set>` writes the trace sets <set>_inj
and <set>_noinj, and data.py builds a config's dataset from one of them (configs/chess_cot410tpp_noinj.yaml).
CANDIDATES (env) is the number of first moves a search tries (cot_gen.py gen --candidates; default: its 8).
SHARDS (env, default 16) with [pods] = SHARDS / 4 keeps every shard on a GPU of its own (32 and 8 for the 320,900 puzzles
of cot320). PUZZLES (env) is the S3 directory of another puzzles.json (default chess/cot410/in; chess/cot320/in: the 320,000 + 900
puzzles of datagen/sft_pool.py, outside every RL set).
"""
import json
import os
import sys

SHARDS = int(os.environ.get("SHARDS", 16))
PUZZLES = os.environ.get("PUZZLES", "chess/cot410/in")


def plans(model, name, pods=4, candidates=None):
    """pod -> its plan: the shards dealt over the pods in order."""
    base = f"chess/bases_pt/{model}"
    more = ["--candidates", str(candidates)] if candidates else []
    job = lambda k: {"run": f"chess/{name}/gen/shard-{k:02d}", "done": "DONE", "share": 1.0, "gpus": 1,
                     "inputs": [base, "chess/pylib", PUZZLES], "cmds": [[
                         "datagen/cot_gen.py", "gen", "--puzzles", f"{PUZZLES}/puzzles.json", "--model", base, "--pylib", "chess/pylib",
                         "--shard", str(k), "--shards", str(SHARDS), "--out", f"chess/{name}/gen/shard-{k:02d}", *more]]}
    return {f"cotgen-{name}-{i}": {"data": [], "jobs": [job(k) for k in range(i, SHARDS, pods)]} for i in range(pods)}


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5) or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    for pod, p in plans(sys.argv[2], sys.argv[3], *map(int, sys.argv[4:]), candidates=int(os.environ.get("CANDIDATES", 0))).items():
        with open(os.path.join(sys.argv[1], f"{pod}.json"), "w") as f:
            json.dump(p, f, indent=1)
        print(pod, "->", [j["run"] for j in p["jobs"]])
