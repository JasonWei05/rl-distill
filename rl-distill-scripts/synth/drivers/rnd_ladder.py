"""The rounded-law RL ladders under a GPU cap: rl_scale_plan.rnd_plans' runs of bands B1 and B2 (4 sizes x 2 rates x 8
batch sizes from the rounded-law bases on the 2^20-puzzle bands, fastrl --reward strict), packed as pack_ladder.py packs
a ladder (GPU groups by memory, 4-GPU pods of like duration, no startup tests), every pod on borrowed capacity; and a
band's small-batch cells (rl_scale_plan.rnd_small_plans: one prompt per update for the 50m, 100m and 200m), its 12 runs
three to a GPU on one 4-GPU pod, chess-rnd-<band>-s1.

    python drivers/rnd_ladder.py --state-dir DIR --code-ref SHA [--bands b1 b2] [--solo] [--matched]
                                 [--prompts 512 --sizes 20m 50m [--tag chess-rndbig]] [--rerun FILE [--tag chess-rndkp]]
                                 [--cap 32] [--also LEDGER.jsonl] [--launch]

--solo (user 2026-12-15, for B3; a new state dir's first pass): every ladder run alone on a GPU with rnd_job's own
memory settings, and the 20m's and 50m's standard-budget runs, the longest, data-parallel on two GPUs (fastrl --gpus 2:
each rank half of every mini-batch's prompts); 4-GPU pods of like duration. The small-batch pod is unchanged.

--matched (user 2026-12-15; with --solo, a new state dir's first pass): the start-matched ladder instead: the 50m's,
100m's and 200m's runs, the small-batch cells included, from their start-matched bases (rl_scale_plan.rndfkl: the
forward-KL students of the 20m), runs named <size>_rndfkl_<BAND>_..., pods chess-rndfkl-<band>-p<k> and -s1. The 20m's
ladder is the rounded-law one. The ledger records it ("matched": true); later passes need not repeat the flag.

--prompts P ... [--sizes S ...] (user 2026-12-16; with --solo, a new state dir's first pass): more rungs of the ladder
instead: only these batch sizes (prompts per update: 512 is 8,192 rollouts, past the ladder's largest, 4,096) for these
sizes (default all), rnd_job's runs to band_budget (the size's standard budget from 32 prompts on), packed as --solo
packs; no small-batch pod; pods <--tag>-<band>-p<k> (default chess-rndbig; a second set of rungs needs its own tag and
state dir). With --matched the rungs are the start-matched ladder's (the sizes' runs from their start-matched bases).
The ledger records them ("prompts", "sizes", "tag"). The equal ladders (rl_scale_plan.RND_TOP) are the ladder as
launched plus --prompts 512 --sizes 20m 50m, --prompts 1024 --sizes 20m and, start-matched, --prompts 512 --sizes 50m.

--rerun FILE (user 2026-12-16; with --solo, a new state dir's first pass): the keep-pad reruns instead: the runs named
in FILE (one a line, as launched: ladder runs, rungs or small-batch cells of the rounded-law ladders, or with --matched
of the start-matched ladder) again with fastrl --keep-pad under their keep-pad names (rl_scale_plan.keep_pad:
<size>_rndkp_<BAND>_..., <size>_rndfklkp_<BAND>_...), each alone on a GPU with its job's own memory settings, packed as
--solo packs; pods <--tag>-<band>-p<k> (default chess-rndkp, chess-rndfklkp with --matched); the bands are the runs'.
The ledger records the names ("rerun") and each row the run it repeats ("of").

A call is one pass. Without --launch it prints the pods and what a pass would launch, and writes nothing. With it, the
first pass writes the pod plans to DIR/plans/ and the ledger DIR/rnd_ladder.json (the code ref and every pod: tag
chess-rnd-<band>-p<k>, plan, GPUs, runs, when launched); every pass then launches, in ledger order (the small-batch
pods, then the bands in turn, a band's pods longest first), the pods not launched yet whose bases are all on S3, while
the GPUs in use stay within --cap. A ledger written before the small-batch cells existed gets their pods on its next
pass, ahead of its pods not launched yet. In use: the GPUs of the ledger's pods and of the pods in --also (lines of {"tag", "gpus"}: this study's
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


TWO = ("20m", "50m")  # --solo: the sizes whose standard-budget runs take two GPUs
TWO_SPEED = 1.7  # the wall-time gain assumed of the second GPU, for the pods' estimated hours


def tag_of(matched, big=False, rerun=False):
    """What the ladder's pod tags start with (big: --prompts' rungs, rerun: --rerun's runs; without --tag)."""
    if rerun:
        return "chess-rndfklkp" if matched else "chess-rndkp"
    return ("chess-rndfklbig" if matched else "chess-rndbig") if big else "chess-rndfkl" if matched else "chess-rnd"


def pack_solo(d, rows, tag):
    """One band's rows (each with band, gpus, h, job) as pods in launch order: its two-GPU runs two to a pod, then its
    other runs four to a pod, each kind longest first; pods <tag>-<band>-p<k>."""
    packed = []
    for gpus in (2, 1):
        rs = sorted((r for r in rows if r["gpus"] == gpus), key=lambda r: -r["h"])
        for i in range(0, len(rs), K.GPUS // gpus):
            g, band = rs[i:i + K.GPUS // gpus], rows[0]["band"]
            name = f"{tag}-{band}-p{len(packed)}"
            ledger = [{k: v for k, v in r.items() if k not in ("h", "job", "band") and (k != "gpus" or v == 2)} for r in g]
            packed.append({"tag": name, "band": band, "path": f"{d}/plans/{name}.json", "gpus": sum(r["gpus"] for r in g),
                           "h": round(max(r["h"] for r in g), 1), "plan": {"data": [f"chess_rlm_{band}"], "jobs": [r["job"] for r in g]}, "rows": ledger})
    return packed


def rerun(d, names, matched=False, tag=None):
    """--rerun's pods in launch order, as solo(): the named runs again with fastrl --keep-pad under their keep-pad names
    (rl_scale_plan.keep_pad), a small-batch cell alone on a GPU with rnd_small_job's own settings too; the bands in
    name order, a band's pods <tag>-<band>-p<k>. A row's "of" is the run it repeats."""
    per_band = {}
    for name in names:
        size, kind, band, p, n, lr = P.rnd_parse(name)
        assert kind == ("rndfkl" if matched else "rnd"), f"{name}: {'not ' if matched else ''}a start-matched run"
        j, budget = (P.rnd_small_job(size, band, n, lr), 2 ** 14 * n) if p == 1 else (P.rnd_job(size, band, p, lr), P.band_budget(size, p))
        assert p > 1 or n in P.RND_SMALL.get(size, ()), name
        assert p == 1 or n == P.N, name
        j = P.keep_pad(P.rndfkl(j, size, band) if matched else j, size, band)
        gpus = 2 if p > 1 and size in TWO and budget == P.BAND_BUDGET[size] else 1
        c = [*j["cmds"][1], *(["--gpus", "2"] if gpus == 2 else [])]  # without the startup test, as solo()
        per_band.setdefault(band, []).append({
            "run": j["run"].rsplit("/", 1)[1], "of": name, "size": size, "B": p * n, "lr": lr, "budget": budget, "share": 1.0, "gpus": gpus, "band": band,
            "h": K.hours(size, p, budget, 1.0) / (TWO_SPEED if gpus == 2 else 1), "job": {**j, "share": 1.0, "gpus": gpus, "cmds": [c]}})
    packed = [pack_solo(d, per_band[band], tag or tag_of(matched, rerun=True)) for band in sorted(per_band)]
    return [pod for turn in itertools.zip_longest(*packed) for pod in turn if pod]


def solo(d, bands, matched=False, prompts=None, sizes=None, tag=None):
    """--solo's pods in launch order, as ladders(): a band's two-GPU runs two to a pod, then its other runs four to a
    pod, each kind longest first. A two-GPU run's ledger row says so ("gpus": 2). matched: the start-matched ladder's
    sizes, each run from its size's start-matched base (rl_scale_plan.rndfkl). prompts: these batch sizes (prompts per
    update) instead of the ladder's eight, for `sizes` (default all), under `tag` (default chess-rndbig)."""
    per_band = []
    for band in bands:
        rows = []
        for size, lrs in P.BAND_LRS.items():
            if (matched and size not in P.RNDFKL_SIZES) or (sizes and size not in sizes):
                continue
            for lr in lrs:
                for p in sorted(prompts or P.MID):
                    j, budget = P.rnd_job(size, band, p, lr), P.band_budget(size, p)
                    j = P.rndfkl(j, size, band) if matched else j
                    gpus = 2 if size in TWO and budget == P.BAND_BUDGET[size] else 1
                    c = [*j["cmds"][1], *(["--gpus", "2"] if gpus == 2 else [])]  # without the startup test, as pack_ladder.runs
                    rows.append({"run": j["run"].rsplit("/", 1)[1], "size": size, "B": p * 16, "lr": lr, "budget": budget, "share": 1.0, "gpus": gpus,
                                 "h": K.hours(size, p, budget, 1.0) / (TWO_SPEED if gpus == 2 else 1), "job": {**j, "share": 1.0, "gpus": gpus, "cmds": [c]}})
        packed = []
        for gpus in (2, 1):
            rs = sorted((r for r in rows if r["gpus"] == gpus), key=lambda r: -r["h"])
            for i in range(0, len(rs), K.GPUS // gpus):
                g, name = rs[i:i + K.GPUS // gpus], f"{tag or tag_of(matched, bool(prompts))}-{band}-p{len(packed)}"
                ledger = [{k: v for k, v in r.items() if k not in ("h", "job") and (k != "gpus" or v == 2)} for r in g]
                packed.append({"tag": name, "band": band, "path": f"{d}/plans/{name}.json", "gpus": sum(r["gpus"] for r in g),
                               "h": round(max(r["h"] for r in g), 1), "plan": {"data": [f"chess_rlm_{band}"], "jobs": [r["job"] for r in g]}, "rows": ledger})
        per_band.append(packed)
    return [pod for turn in itertools.zip_longest(*per_band) for pod in turn if pod]


SMALL_MEM = {"50m": (16, 16), "100m": (12, 16), "200m": (8, 16)}  # size: (micro-batch rows, sampler GB) of a run on a third of a GPU


def small(d, bands, matched=False):
    """A band's small-batch pod: rnd_small_plans' runs without their startup tests, three to a GPU. matched: each from
    its size's start-matched base (rl_scale_plan.rndfkl)."""
    packed = []
    for band in bands:
        jobs, rows = [], []
        for name, plan in P.rnd_small_plans(band).items():
            j, size = plan["jobs"][0], name.split("_")[0]
            if matched:
                j = P.rndfkl(j, size, band)
                name = j["run"].rsplit("/", 1)[1]
            c, n = list(j["cmds"][1]), int(name.split("_n")[1].split("_")[0])
            c[c.index("--micro") + 1], c[c.index("--decode-mem-gb") + 1] = map(str, SMALL_MEM[size])
            jobs.append({**j, "share": 1 / 3, "cmds": [c]})
            rows.append({"run": name, "size": size, "B": n, "lr": float(c[c.index("--lr") + 1]), "budget": int(c[c.index("--val-rollouts") + 1]),
                         "share": 0.333})
        tag = f"{tag_of(matched)}-{band}-s1"  # chess-rnd-<band>-s0: the first start, without the early validations, cancelled after 15 minutes
        packed.append({"tag": tag, "band": band, "path": f"{d}/plans/{tag}.json", "gpus": 4, "h": 12.0,
                       "plan": {"data": [f"chess_rlm_{band}"], "jobs": jobs}, "rows": rows})
    return packed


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
    ap.add_argument("--bands", nargs="+", default=list(P.RND_BANDS[:2]), choices=P.RND_BANDS)
    ap.add_argument("--solo", action="store_true", help="a new ledger's ladder runs one per GPU, the 20m's and 50m's standard-budget runs on two")
    ap.add_argument("--matched", action="store_true", help="a new ledger's ladder is the start-matched one (with --solo): the 50m, 100m and 200m from the 20m's forward-KL students")
    ap.add_argument("--prompts", type=int, nargs="+", help="a new ledger's ladder is these batch sizes only (prompts per update; with --solo), no small-batch pod")
    ap.add_argument("--sizes", nargs="+", choices=list(P.BAND_LRS), help="with --prompts: these sizes only")
    ap.add_argument("--rerun", help="a new ledger's ladder is the runs named in this file (one a line, as launched; with --solo), "
                    "run again with fastrl --keep-pad under their keep-pad names; no small-batch pod")
    ap.add_argument("--tag", help="with --prompts or --rerun: what the pods' tags start with (default chess-rndbig, chess-rndkp)")
    ap.add_argument("--cap", type=int, default=CAP, help="GPUs in use at most, with the --also pods")
    ap.add_argument("--also", action="append", default=[], help="a jsonl ledger of other pods that count towards the cap")
    ap.add_argument("--launch", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.state_dir):
        ap.error(f"--state-dir {a.state_dir} is not a directory")
    if a.matched and not a.solo:
        ap.error("--matched packs as --solo does: give both")
    if a.prompts and not a.solo:
        ap.error("--prompts packs as --solo does: give both")
    if a.rerun and (not a.solo or a.prompts):
        ap.error("--rerun packs as --solo does and is not --prompts: give --solo, not --prompts")
    if a.sizes and not a.prompts:
        ap.error("--sizes goes with --prompts")
    if a.tag and not (a.prompts or a.rerun):
        ap.error("--tag goes with --prompts or --rerun")
    d = os.path.abspath(a.state_dir)
    path = f"{d}/rnd_ladder.json"
    entry = lambda pod: {**{k: v for k, v in pod.items() if k != "plan"}, "launched": None}
    if os.path.exists(path):
        ledger = read_json(path)
        if ledger["code"] != a.code_ref:
            sys.exit(f"{path} was launched at code {ledger['code']}, not {a.code_ref}")
        tags = {pod["tag"] for pod in ledger["pods"]}
        packed = [] if ledger.get("prompts") or ledger.get("rerun") else [  # a ledger from before the small-batch cells gets them; --prompts' and --rerun's have none
            pod for pod in small(d, ledger["bands"], ledger.get("matched", False)) if pod["tag"] not in tags]
        first = next((i for i, pod in enumerate(ledger["pods"]) if not pod["launched"]), len(ledger["pods"]))
        ledger["pods"][first:first] = map(entry, packed)
    elif a.rerun:
        names = [line.strip() for line in open(a.rerun) if line.strip()]
        packed = rerun(d, names, a.matched, a.tag)
        ledger = {"code": a.code_ref, "bands": sorted({pod["band"] for pod in packed}), "solo": True, **({"matched": True} if a.matched else {}),
                  "rerun": names, "tag": a.tag or tag_of(a.matched, rerun=True), "pods": list(map(entry, packed))}
    else:
        packed = solo(d, a.bands, a.matched, a.prompts, a.sizes, a.tag) if a.prompts else (
            small(d, a.bands, a.matched) + (solo(d, a.bands, a.matched) if a.solo else ladders(d, a.bands)))
        ledger = {"code": a.code_ref, "bands": a.bands, **({"solo": True} if a.solo else {}), **({"matched": True} if a.matched else {}),
                  **({"prompts": a.prompts, "sizes": a.sizes or list(P.BAND_LRS), "tag": a.tag or tag_of(a.matched, True)} if a.prompts else {}),
                  "pods": list(map(entry, packed))}
    base = P.rndfkl_base if ledger.get("matched") else P.rnd_base
    if a.launch and packed:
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
        bases = sorted({base(row["size"]) for row in pod["rows"]})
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
