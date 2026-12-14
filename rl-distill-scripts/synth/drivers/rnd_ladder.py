"""The rounded-law RL ladders under a GPU cap: rl_scale_plan.rnd_plans' runs of bands B1 and B2 (4 sizes x 2 rates x 8
batch sizes from the rounded-law bases on the 2^20-puzzle bands, fastrl --reward strict), packed as pack_ladder.py packs
a ladder (GPU groups by memory, 4-GPU pods of like duration, no startup tests), every pod on borrowed capacity.

    python drivers/rnd_ladder.py --state-dir DIR --code-ref SHA [--bands b1 b2] [--cap 32] [--also LEDGER.jsonl] [--launch]

A call is one pass. Without --launch it prints the pods and what a pass would launch, and writes nothing. With it, the
first pass writes the pod plans to DIR/plans/ and the ledger DIR/rnd_ladder.json (the code ref and every pod: tag
chess-rnd-<band>-p<k>, plan, GPUs, runs, when launched); every pass then launches, in ledger order (the bands in turn, a
band's pods longest first), the pods not launched yet whose bases are all on S3, while the GPUs in use stay within
--cap. In use: the GPUs of the ledger's pods and of the pods in --also (lines of {"tag", "gpus"}: this study's
pretraining and SFT pods) whose supervisor is up. A pod is launched once: a tag with a supervisor state dir is taken as
launched. Run it again (a cron) until the ledger's pods are all launched; it exits 0 with nothing to do.
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from drivers import pack_ladder as K, paths, pods  # noqa: E402
from files import read_json, write_json  # noqa: E402
from plans import rl_scale_plan as P  # noqa: E402

CAP = 32  # GPUs: the study's four nodes


def ladders(d, bands):
    """The pods in launch order: the bands in turn, a band's pods longest first. A pod: tag, band, plan path, plan, GPUs,
    estimated hours and its runs' ledger rows."""
    per_band = []
    for band in bands:
        packed = []
        for k, groups in enumerate(K.pack(K.runs(band, rnd=True))):
            rs, tag = [r for g in groups for r in g], f"chess-rnd-{band}-p{k}"
            rows = [{"run": r["name"], "size": r["size"], "B": r["p"] * 16, "lr": r["lr"], "budget": r["budget"], "share": round(r["share"], 3)}
                    for r in rs]
            packed.append({"tag": tag, "band": band, "path": f"{d}/plans/{tag}.json", "gpus": len(groups), "h": round(max(r["h"] for r in rs), 1),
                           "plan": {"data": [f"chess_rlm_{band}"], "jobs": [r["job"] for r in rs]}, "rows": rows})
        per_band.append(packed)
    return [pod for turn in itertools.zip_longest(*per_band) for pod in turn if pod]


def on_s3(path):
    return subprocess.run(["aws", "s3", "ls", f"{paths.S3}/{path}"], capture_output=True, env=pods.env()).returncode == 0


def in_use(ledger, also):
    """GPUs of the ledger's launched pods and of `also`'s pods whose supervisor is up."""
    mine = [(pod["tag"], pod["gpus"]) for pod in ledger["pods"] if pod["launched"]]
    return sum(gpus for tag, gpus in mine + also if pods.alive(tag))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dir", required=True, help="where the plans and the ledger go; must exist")
    ap.add_argument("--code-ref", required=True, help="the commit of the main checkout the pods run")
    ap.add_argument("--bands", nargs="+", default=list(P.RND_BANDS), choices=P.RND_BANDS)
    ap.add_argument("--cap", type=int, default=CAP, help="GPUs in use at most, with the --also pods")
    ap.add_argument("--also", action="append", default=[], help="a jsonl ledger of other pods that count towards the cap")
    ap.add_argument("--launch", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.state_dir):
        ap.error(f"--state-dir {a.state_dir} is not a directory")
    d = os.path.abspath(a.state_dir)
    path = f"{d}/rnd_ladder.json"
    if os.path.exists(path):
        ledger = read_json(path)
        if ledger["code"] != a.code_ref:
            sys.exit(f"{path} was launched at code {ledger['code']}, not {a.code_ref}")
    else:
        packed = ladders(d, a.bands)
        ledger = {"code": a.code_ref, "bands": a.bands, "pods": [{**{k: v for k, v in pod.items() if k != "plan"}, "launched": None} for pod in packed]}
        if a.launch:
            os.makedirs(f"{d}/plans", exist_ok=True)
            for pod in packed:
                write_json(pod["path"], pod["plan"])
            write_json(path, ledger)
    also = [(row["tag"], row["gpus"]) for name in a.also for row in map(json.loads, open(name))]
    used, failed = in_use(ledger, also), []
    print(f"{sum(len(pod['rows']) for pod in ledger['pods'])} runs in {len(ledger['pods'])} pods, "
          f"{sum(bool(pod['launched']) for pod in ledger['pods'])} launched; {used} of {a.cap} GPUs in use")
    for pod in ledger["pods"]:
        if pod["launched"]:
            continue
        if a.launch and pods.known([pod["tag"]]):  # launched by an earlier pass that did not get to write the ledger
            pod["launched"] = "before"
            continue
        bases = sorted({P.rnd_base(row["size"]) for row in pod["rows"]})
        missing = [b for b in bases if not on_s3(f"{b}/config.json")]
        if missing or used + pod["gpus"] > a.cap:
            print(f"  {pod['tag']}: {pod['gpus']} GPUs, {len(pod['rows'])} runs, ~{pod['h']:.0f} h: waits for "
                  + (" ".join(missing) if missing else "GPUs"))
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
    if a.launch:
        write_json(path, ledger)
    if failed:
        sys.exit(f"not submitted: {' '.join(failed)}: the next pass tries them again")


if __name__ == "__main__":
    main()
