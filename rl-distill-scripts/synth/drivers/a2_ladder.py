"""The approach-2 RL ladders under a GPU cap (user 2027-01-02: "3 sizes, 3 starting points, 3 difficulties, 5 compute
budgets, 3 seeds"): RL from the approach-2 starting models, the 10m, 20m and 50m pretrained on the same number of
tokens at levels 2, 3 and 4 (5.754B, 28.77B, 115.1B) and fine-tuned (chess/bases/a2l<L>_<size>@<SFT steps>), and the
20m and 50m of each level start-matched to that level's 10m (chess/bases/a2l<L>m_<size>: fkl.py at 4e-3, the original
500-token study's rate), on bands B1-B3 (chess_rl5_<band>) at three seeds.

The 500-token ladder's run (rl_scale_plan.lv_job with fastrl --reward strict, F_AT validations with the weights kept)
at one rate a size, its smaller one (T5_LRS: 8e-5 for the 10m and 20m, 5.66e-5 for the 50m), and the user's batch
ladder, the same on every band and level (rollouts per update):

    10m   1,024 and 2,048 to a quarter of the budget; 4,096 and 8,192 to the full budget (2^24 rollouts)
    20m   512 and 1,024 to a quarter;                 2,048 and 4,096 to the full budget (2^23)
    50m   128, 256 and 512 to a quarter;              1,024 and 2,048 to the full budget (2^22)

A start-matched size runs its size's ladder. The small batches stop at a quarter because the best batch roughly
doubles per 4x of compute: they are candidates only at the small budgets of the comparison (1/64, 1/16 and 1/4 of the
full budget; 1/2 and 1 are the large batches'). Every budget is a validation with its weights kept (F_AT).

Runs <size>_a2l<L>[m]_<BAND>_b<prompts>x4_n16_lr<rate>[_s<seed>]_lv under runs/chess_rl5_<band>/rls/ (m: from the
start-matched base; seed 0 unnamed, as reports.curves.seeded names the seeds). A full-budget run takes two GPUs (fastrl
--gpus 2), a quarter-budget run one; two-GPU pods chess-a2l<L>-<band>-s<seed>-p<k> on borrowed capacity: a two-GPU run
alone, the one-GPU runs two to a pod. Launch order: a level and band at a time, its pods of every seed the longest first.

    python drivers/a2_ladder.py --state-dir DIR --code-ref SHA [--levels 2 3 4] [--bands b1 b2 b3] [--seeds 0 1 2]
        [--cap 80] [--also LEDGER.jsonl] [--launch]

A call is one pass. Without --launch it prints the pods and what a pass would launch, and writes nothing. With it, the
first pass writes the pod plans to DIR/plans/ and the ledger DIR/a2_ladder.json (the code ref and every pod: tag, plan,
GPUs, level, band, seed, runs, when launched) and DIR/a2_ladder_pods.jsonl (lines of {"tag", "gpus"}: other drivers'
--also); every pass then launches, in ledger order, the pods not launched yet whose bases and band data are on S3,
while the GPUs in use stay within --cap. In use: the GPUs of the ledger's pods and of the pods in --also whose
supervisor is up. A pod is launched once: a tag with a supervisor state dir is taken as launched.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from drivers import pack_ladder as K, pods  # noqa: E402
from drivers.rnd_ladder import TWO_SPEED, in_use, on_s3  # noqa: E402
from drivers.t5_ladder import hours  # noqa: E402
from files import read_json, write_json  # noqa: E402
from plans import rl_scale_plan as P  # noqa: E402
from reports.curves import seeded  # noqa: E402

CAP = 80  # GPUs (user 2027-01-02)
LEVELS, SIZES, MATCHED, SEEDS = (2, 3, 4), ("10m", "20m", "50m"), ("20m", "50m"), (0, 1, 2)
SFT_STEPS = {2: 2500, 3: 5000, 4: 10000}  # the fine-tuning steps of a level
FULL = {"10m": (4096, 8192), "20m": (2048, 4096), "50m": (1024, 2048)}  # rollouts per update, run to the full budget
QUARTER = {"10m": (1024, 2048), "20m": (512, 1024), "50m": (128, 256, 512)}  # run to a quarter of it
BUDGETS = (64, 16, 4, 2, 1)  # the comparison's compute budgets: the full budget over these


def base(level, size, matched=False):
    """The starting model of a size at a level: fine-tuned, or (matched) its start-matched copy."""
    return f"chess/bases/a2l{level}m_{size}" if matched else f"chess/bases/a2l{level}_{size}@{SFT_STEPS[level]}"


def word(level, matched=False):
    return f"a2l{level}" + "m" * matched


def name(size, level, matched, band, rollouts, seed=0):
    prompts, n = P.t5_cell(rollouts)
    return seeded(f"{size}_{word(level, matched)}_{band.upper()}_b{prompts}x{P.MINIBATCHES}_n{n}_lr{min(P.T5_LRS[size]):g}_lv", seed)


def budget(size, rollouts):
    return P.T5_BUDGET[size] // (1 if rollouts in FULL[size] else 4)


def cells():
    """(size, matched, rollouts per update) of every run of one level, band and seed: 22."""
    return [(size, matched, b) for size, matched in [(s, False) for s in SIZES] + [(s, True) for s in MATCHED] for b in QUARTER[size] + FULL[size]]


def job(size, level, matched, band, rollouts, seed=0):
    """The run's job: one fastrl command (no startup test), on two GPUs when it runs to the full budget."""
    (prompts, n), full = P.t5_cell(rollouts), rollouts in FULL[size]
    j = P.lv_job(base(level, size, matched), P.T5_MICRO[size], name(size, level, matched, band, rollouts, seed), prompts, min(P.T5_LRS[size]),
                 budget(size, rollouts), P.F_AT, data=P.t5_data(band), n=n)
    cmd = [*j["cmds"][1], "--reward", "strict", *(["--gpus", "2"] if full else [])]
    cmd[cmd.index("--seed") + 1] = str(seed)
    return {**j, "share": 1.0, "gpus": 2 if full else 1, "cmds": [cmd]}


def rows(level, band, seed):
    """One level, band and seed's runs, each with gpus, h (estimated wall hours), its job and its ledger row."""
    out = []
    for size, matched, b in cells():
        j = job(size, level, matched, band, b, seed)
        out.append({"gpus": j["gpus"], "h": hours(size, b, budget(size, b)) / (TWO_SPEED if j["gpus"] == 2 else 1), "job": j,
                    "row": {"run": j["run"].rsplit("/", 1)[1], "size": size, "matched": matched, "B": b, "lr": min(P.T5_LRS[size]),
                            "budget": budget(size, b), "seed": seed, "share": 1.0, **({"gpus": 2} if j["gpus"] == 2 else {})}})
    return out


def pack(d, level, band, seed):
    """One level, band and seed's two-GPU pods: its two-GPU runs alone, then its one-GPU runs two to a pod, each kind
    longest first."""
    packed, rs = [], rows(level, band, seed)
    for gpus in (2, 1):
        kind = sorted((r for r in rs if r["gpus"] == gpus), key=lambda r: -r["h"])
        for i in range(0, len(kind), 2 // gpus):
            g, tag = kind[i:i + 2 // gpus], f"chess-a2l{level}-{band}-s{seed}-p{len(packed)}"
            packed.append({"tag": tag, "level": level, "band": band, "seed": seed, "path": f"{d}/plans/{tag}.json", "gpus": sum(r["gpus"] for r in g),
                           "h": round(max(r["h"] for r in g), 1), "plan": {"data": [P.t5_data(band)], "jobs": [r["job"] for r in g]},
                           "rows": [r["row"] for r in g]})
    return packed


def ladder(d, levels, bands, seeds):
    """Every pod: a level and band at a time (its three seeds finish together, and its distillations can start), each
    one's pods the longest first."""
    return [pod for level in levels for band in bands
            for pod in sorted((pod for seed in seeds for pod in pack(d, level, band, seed)), key=lambda pod: -pod["h"])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dir", required=True, help="where the plans and the ledger go; must exist")
    ap.add_argument("--code-ref", required=True, help="the commit of the main checkout the pods run")
    ap.add_argument("--levels", nargs="+", type=int, default=list(LEVELS), choices=LEVELS)
    ap.add_argument("--bands", nargs="+", default=list(P.RND_BANDS), choices=P.RND_BANDS)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--cap", type=int, default=CAP, help="GPUs in use at most, with the --also pods")
    ap.add_argument("--also", action="append", default=[], help="a jsonl ledger of other pods that count towards the cap")
    ap.add_argument("--launch", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.state_dir):
        ap.error(f"--state-dir {a.state_dir} is not a directory")
    d = os.path.abspath(a.state_dir)
    path, packed = f"{d}/a2_ladder.json", []
    if os.path.exists(path):
        ledger = read_json(path)
        if ledger["code"] != a.code_ref:
            sys.exit(f"{path} was launched at code {ledger['code']}, not {a.code_ref}")
    else:
        packed = ladder(d, a.levels, a.bands, a.seeds)
        ledger = {"code": a.code_ref, "levels": a.levels, "bands": a.bands, "seeds": a.seeds,
                  "pods": [{**{k: v for k, v in pod.items() if k != "plan"}, "launched": None} for pod in packed]}
    if a.launch and packed:
        os.makedirs(f"{d}/plans", exist_ok=True)
        for pod in packed:
            write_json(pod["path"], pod["plan"])
        write_json(path, ledger)
    also = [(row["tag"], row["gpus"]) for name_ in a.also for row in map(json.loads, open(name_))]
    used, failed, there = in_use(ledger, also), [], {}
    print(f"{sum(len(pod['rows']) for pod in ledger['pods'])} runs in {len(ledger['pods'])} pods, "
          f"{sum(bool(pod['launched']) for pod in ledger['pods'])} launched; {used} of {a.cap} GPUs in use")
    for pod in ledger["pods"]:
        if pod["launched"]:
            continue
        if a.launch and pods.known([pod["tag"]]):  # launched by an earlier pass that did not get to write the ledger
            pod["launched"] = "before"
            continue
        if used + pod["gpus"] > a.cap:
            continue  # a smaller or later pod may still fit; nothing is printed for the many that wait
        needs = sorted({f"{base(pod['level'], row['size'], row['matched'])}/config.json" for row in pod["rows"]}) + [f"data/{P.t5_data(pod['band'])}/meta.json"]
        for x in needs:
            if x not in there:
                there[x] = on_s3(x)
        missing = [x.rsplit("/", 1)[0] for x in needs if not there[x]]
        if missing:
            print(f"  {pod['tag']}: waits for {' '.join(missing)}")
            continue
        used += pod["gpus"]
        if not a.launch:
            print(f"  {pod['tag']}: {pod['gpus']} GPUs, {len(pod['rows'])} runs, ~{pod['h']:.0f} h: would launch")
            continue
        rc, line = pods.launch(pod["tag"], pod["path"], pod["gpus"], True, a.code_ref, K.DEADLINE)
        print(f"  {pod['tag']}: {line[:100]}")
        if rc:
            failed.append(pod["tag"])
            used -= pod["gpus"]
        else:
            pod["launched"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
            with open(f"{d}/a2_ladder_pods.jsonl", "a") as f:
                f.write(json.dumps({"tag": pod["tag"], "gpus": pod["gpus"]}) + "\n")
    if a.launch:
        write_json(path, ledger)
    if failed:
        sys.exit(f"not submitted: {' '.join(failed)}: the next pass tries them again")


if __name__ == "__main__":
    main()
