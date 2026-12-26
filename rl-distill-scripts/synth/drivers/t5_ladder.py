"""The 500-token RL ladders under a GPU cap: rl_scale_plan.t5_runs' runs of bands B1-B3 (4 sizes x 2 rates x 10 batch
sizes from the bases chess/bases/cot320k4x2_<size>@10000, on the 2^20-puzzle bands built against their SFT config,
chess_rl5_<band>; fastrl --reward strict), packed as drivers/rnd_ladder.py --solo packs: every run alone on a GPU with
its job's own memory settings, and the 10m's, 20m's and 50m's standard-budget runs, the longest, data-parallel on two
GPUs (fastrl --gpus 2: each rank half of every mini-batch's prompts); 4-GPU pods of like duration,
chess-t5-<band>-p<k>, every pod on borrowed capacity.

--matched (user 2026-12-21): the start-matched ladder instead: rl_scale_plan.t5m_runs' runs, the 20m, 50m and 100m from
their start-matched bases (t5m_base: forward-KL students of the 10m), named <size>_t5m_<BAND>_..., on the same data and
with the same flags and packing; pods chess-t5m-<band>-p<k>. Its state dir is its own; the ledger says "matched".
--word t5w (with --matched): the students distilled with weight decay 0.1 instead (rl_scale_plan.T5M_BASES), runs
<size>_t5w_<BAND>_..., pods chess-t5w-<band>-p<k>; the ledger records the word.

    python drivers/t5_ladder.py --state-dir DIR --code-ref SHA [--bands b1 b2 b3] [--matched] [--cap 120] [--also LEDGER.jsonl] [--launch]

A call is one pass. Without --launch it prints the pods and what a pass would launch, and writes nothing. With it, the
first pass writes the pod plans to DIR/plans/ and the ledger DIR/t5_ladder.json (the code ref and every pod: tag, plan,
GPUs, runs, when launched); every pass then launches, in ledger order (the bands in turn, a band's pods longest
first), the pods not launched yet whose bases and band data are on S3, while the GPUs in use stay within --cap (user
2026-12-20: 120 borrowed). In use: the GPUs of the ledger's pods and of the pods in --also (lines of {"tag", "gpus"}:
this study's other pods) whose supervisor is up. A pod is launched once: a tag with a supervisor state dir is taken as
launched. Run it again until the ledger's pods are all launched; it exits 0 with nothing to do.
"""
import argparse
import itertools
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from drivers import pack_ladder as K, pods  # noqa: E402
from drivers.rnd_ladder import TWO_SPEED, in_use, on_s3  # noqa: E402
from files import read_json, write_json  # noqa: E402
from plans import rl_scale_plan as P  # noqa: E402

CAP = 120  # borrowed GPUs (user 2026-12-20)
TWO = ("10m", "20m", "50m")  # the sizes whose standard-budget runs take two GPUs
# hours per 1M training rollouts alone on a GPU: a guess from pack_ladder.HPM (rollouts of full-length traces) for the
# half-length traces of these bases; it only orders the pods and groups runs of like duration
HPM = {"10m": 1.2, "20m": 1.6, "50m": 3.0, "100m": 3.3}


def hours(size, rollouts, budget):
    """Estimated wall hours of a run alone on a GPU: its training rollouts and its validations' (300 puzzles x 32)."""
    nval = len([x for x in P.F_AT if x % (P.MINIBATCHES * rollouts) == 0 and x < budget]) + 1
    return HPM[size] * (budget + 0.5 * nval * 300 * 32) / 2 ** 20 * (1.5 if rollouts <= 128 else 1.0)


def rows(band, matched=False, word="t5m"):
    """A band's runs, each with band, gpus, h (estimated wall hours), its job without the startup test and its ledger row.
    matched: the start-matched ladder's (rl_scale_plan.t5m)."""
    out = []
    for size, b, lr in P.t5m_runs(band) if matched else P.t5_runs(band):
        j, budget = P.t5_job(size, band, b, lr), P.t5_budget(size, b)
        j = P.t5m(j, size, band, word) if matched else P.t5k(j, size, band) if word == P.T5K else j
        gpus = 2 if size in TWO and budget == P.T5_BUDGET[size] else 1
        c = [*j["cmds"][1], *(["--gpus", "2"] if gpus == 2 else [])]
        out.append({"band": band, "gpus": gpus, "h": hours(size, b, budget) / (TWO_SPEED if gpus == 2 else 1),
                    "job": {**j, "share": 1.0, "gpus": gpus, "cmds": [c]},
                    "row": {"run": j["run"].rsplit("/", 1)[1], "size": size, "B": b, "lr": lr, "budget": budget, "share": 1.0,
                            **({"gpus": 2} if gpus == 2 else {})}})
    return out


def pack(d, band, matched=False, word="t5m", pod_gpus=K.GPUS):
    """One band's pods in launch order: its two-GPU runs two to a pod, then its other runs four to a pod, each kind
    longest first; pods chess-t5-<band>-p<k> (matched: chess-t5m-<band>-p<k>). pod_gpus: the GPUs of a pod instead of four
    (2: a two-GPU run alone, the others two to a pod; smaller pods are admitted sooner on a busy cluster)."""
    packed, rs = [], rows(band, matched, word)
    for gpus in (2, 1):
        kind = sorted((r for r in rs if r["gpus"] == gpus), key=lambda r: -r["h"])
        for i in range(0, len(kind), pod_gpus // gpus):
            g, tag = kind[i:i + pod_gpus // gpus], f"chess-{word if matched or word == P.T5K else 't5'}-{band}-p{len(packed)}"
            packed.append({"tag": tag, "band": band, "path": f"{d}/plans/{tag}.json", "gpus": sum(r["gpus"] for r in g),
                           "h": round(max(r["h"] for r in g), 1), "plan": {"data": [P.t5k_data(band) if word == P.T5K else P.t5_data(band)], "jobs": [r["job"] for r in g]},
                           "rows": [r["row"] for r in g]})
    return packed


def ladder(d, bands, matched=False, word="t5m", pod_gpus=K.GPUS):
    """The pods in launch order: the bands in turn, a band's pods longest first."""
    return [pod for turn in itertools.zip_longest(*(pack(d, band, matched, word, pod_gpus) for band in bands)) for pod in turn if pod]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dir", required=True, help="where the plans and the ledger go; must exist")
    ap.add_argument("--code-ref", required=True, help="the commit of the main checkout the pods run")
    ap.add_argument("--bands", nargs="+", default=list(P.RND_BANDS), choices=P.RND_BANDS)
    ap.add_argument("--matched", action="store_true", help="the start-matched ladder: the 20m, 50m and 100m from the 10m's forward-KL students")
    ap.add_argument("--word", default="t5m", choices=sorted([*P.T5M_BASES, P.T5K]), help="with --matched: which students (t5w: weight decay 0.1); "
                    "without it, t5k: the data-constrained ladder (the 1,024-puzzle bands chess_rl5k_<band>, runs <size>_t5k_<BAND>_..., pods chess-t5k-<band>-p<k>)")
    ap.add_argument("--pod-gpus", type=int, default=K.GPUS, choices=(2, 4), help="GPUs of a pod (the first pass packs with it; later passes read the ledger)")
    ap.add_argument("--cap", type=int, default=CAP, help="GPUs in use at most, with the --also pods")
    ap.add_argument("--also", action="append", default=[], help="a jsonl ledger of other pods that count towards the cap")
    ap.add_argument("--launch", action="store_true")
    a = ap.parse_args(argv)
    if (a.word == P.T5K and a.matched) or (not a.matched and a.word not in ("t5m", P.T5K)):
        ap.error("--word t5k is the data-constrained ladder (without --matched); t5m and t5w are --matched's")
    if not os.path.isdir(a.state_dir):
        ap.error(f"--state-dir {a.state_dir} is not a directory")
    d = os.path.abspath(a.state_dir)
    path, packed = f"{d}/t5_ladder.json", []
    if os.path.exists(path):
        ledger = read_json(path)
        if ledger["code"] != a.code_ref:
            sys.exit(f"{path} was launched at code {ledger['code']}, not {a.code_ref}")
        if bool(ledger.get("matched")) != a.matched:
            sys.exit(f"{path} is {'' if ledger.get('matched') else 'not '}a start-matched ladder's ledger")
        if a.matched and ledger.get("word", "t5m") != a.word:
            sys.exit(f"{path} is the {ledger.get('word', 't5m')} ladder's ledger, not {a.word}'s")
        if not a.matched and (ledger.get("word") == P.T5K) != (a.word == P.T5K):
            sys.exit(f"{path} is {'' if ledger.get('word') == P.T5K else 'not '}the data-constrained ladder's ledger")
    else:
        packed = ladder(d, a.bands, a.matched, a.word, a.pod_gpus)
        ledger = {"code": a.code_ref, "bands": a.bands, **({"matched": True} if a.matched else {}),
                  **({"word": a.word} if a.word != "t5m" else {}),
                  "pods": [{**{k: v for k, v in pod.items() if k != "plan"}, "launched": None} for pod in packed]}
    if a.launch and packed:
        os.makedirs(f"{d}/plans", exist_ok=True)
        for pod in packed:
            write_json(pod["path"], pod["plan"])
        write_json(path, ledger)
    also = [(row["tag"], row["gpus"]) for name in a.also for row in map(json.loads, open(name))]
    used, failed, there = in_use(ledger, also), [], {}
    print(f"{sum(len(pod['rows']) for pod in ledger['pods'])} runs in {len(ledger['pods'])} pods, "
          f"{sum(bool(pod['launched']) for pod in ledger['pods'])} launched; {used} of {a.cap} GPUs in use")
    for pod in ledger["pods"]:
        if pod["launched"]:
            continue
        if a.launch and pods.known([pod["tag"]]):  # launched by an earlier pass that did not get to write the ledger
            pod["launched"] = "before"
            continue
        base = (lambda size: P.t5m_base(size, a.word)) if a.matched else P.t5_base
        needs = sorted({f"{base(row['size'])}/config.json" for row in pod["rows"]}) + [f"data/{P.t5k_data(pod['band']) if a.word == P.T5K else P.t5_data(pod['band'])}/meta.json"]
        for x in needs:
            if x not in there:
                there[x] = on_s3(x)
        missing = [x.rsplit("/", 1)[0] for x in needs if not there[x]]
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
