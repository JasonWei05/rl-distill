"""An RL ladder on 4-GPU ScaleTrain pods. The runs are rl_scale_plan.band_plans(band)'s (4 sizes x 2 rates x 8 batch
sizes, the standard budgets, small batches stopping at 2^18 rollouts per prompt per update) without their startup tests,
packed onto GPUs by memory: the 20m two per GPU at the standard budget and three per GPU at the small batches, the 50m
two per GPU, the 100m and 200m one per GPU at the standard budget and two per GPU at the small batches (micro-batch rows
and the sampler's memory scaled down with the share: MEM). GPU groups of like duration share a pod; the longer half of
the pods run on dedicated GPUs, the shorter half on borrowed ones.

--fkl: the ladder of the forward-KL students instead (chess/bases/fkl20m_<size>_5B: the 50m, 100m and 200m 5B bases
distilled from the 20m 5B base with fkl.py): the same runs for those three sizes, with the student as the base and the
run named <size>_fkl_<BAND>_... (W&B id rls-<name>).

    python drivers/pack_ladder.py b3 --state-dir DIR --code-ref SHA [--fkl] [--launch]

Without --launch it prints the pods and writes nothing. With it: the pod plans to DIR/plans_<band>/ (--fkl: DIR/plans/),
the ledger DIR/runs_<band>.json (--fkl: DIR/runs.json; every run's pod tag, plan, pool and share, and the code ref), then
one supervised pod per plan, chess-<band>-p<k> (--fkl: chess-fkl-<band>-p<k>). A ledger that exists, or a supervisor
state dir of one of the tags, is a ladder already launched: --launch refuses before it writes anything (the launcher
would replace the supervisors of the same tags). The ledger lists every pod; the call exits non-zero naming the tags the
launcher did not accept. The ladders that ran: ledgers/README.md.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from drivers import pods  # noqa: E402
from files import write_json  # noqa: E402
from plans import rl_scale_plan as P  # noqa: E402

GPUS, DEADLINE = 4, 120  # GPUs of a pod, its deadline in hours
HPM = {"20m": 2.9, "50m": 5.5, "100m": 6.0, "200m": 12.0}  # hours per 1M training rollouts alone on a GPU (B2 dedicated runs)
SLOW = {1.0: 1.0, 0.5: 1.4, 1 / 3: 1.8}  # wall-time factor when sharing a GPU (small models leave most of it idle)
# (size, GPU share): (micro-batch rows, sampler GB) of a run that shares its GPU; a run alone keeps band_job's
MEM = {("20m", 0.5): (32, 24), ("20m", 1 / 3): (16, 16), ("50m", 0.5): (16, 24), ("100m", 0.5): (12, 24), ("200m", 0.5): (8, 24)}
FKL_SIZES = ("50m", "100m", "200m")  # the forward-KL students; their teacher's (the 20m's) ladder is the band's own


def hours(size, prompts, budget, share):
    """Estimated wall hours of a run at its GPU share."""
    nval = len([x for x in P.F_AT if x % (P.MINIBATCHES * prompts * P.N) == 0 and x < budget]) + 1
    eff = budget + 0.5 * nval * 300 * 32  # validation sampling, about half the cost of a training rollout
    return HPM[size] * eff / 2 ** 20 * (1.5 if prompts <= 8 else 1.0) * SLOW[share]


def runs(band, fkl=False, rnd=False):
    """The ladder's runs in band_plans' order, each a row: name, size, p (prompts per update), lr, budget, share, h
    (estimated wall hours) and job (band_job's, without the startup tests, at that share and its memory settings).
    rnd: the rounded-law ladder's instead (rl_scale_plan.rnd_job; drivers/rnd_ladder.py launches it)."""
    out = []
    for size in (FKL_SIZES if fkl else P.BAND_LRS):
        for lr in P.BAND_LRS[size]:
            for p in sorted(P.MID):
                j, budget = (P.rnd_job if rnd else P.band_job)(size, band, p, lr), P.band_budget(size, p)
                c, name, full = list(j["cmds"][1]), j["run"].rsplit("/", 1)[1], budget == P.BAND_BUDGET[size]
                share = {"20m": 0.5 if full else 1 / 3, "50m": 0.5, "100m": 1.0 if full else 0.5, "200m": 1.0 if full else 0.5}[size]
                if fkl:
                    name = f"{size}_fkl_{band.upper()}_b{p}x{P.MINIBATCHES}_n{P.N}_lr{lr:g}_lv"
                    base, run = f"chess/bases/fkl20m_{size}_5B", f"runs/chess_rlb_{band.lower()}full/rls/{name}"
                    for flag, value in (("--base", base), ("--out", run), ("--wandb-id", f"rls-{name}")):
                        c[c.index(flag) + 1] = value
                    j = {**j, "run": run, "inputs": [base]}
                if (size, share) in MEM:
                    c[c.index("--micro") + 1], c[c.index("--decode-mem-gb") + 1] = map(str, MEM[size, share])
                out.append({"name": name, "size": size, "p": p, "lr": float(c[c.index("--lr") + 1]), "budget": budget, "share": share,
                            "h": hours(size, p, budget, share), "job": {**j, "share": share, "cmds": [c]}})
    return out


def pack(rows):
    """Pods of GPUS GPU groups, longest first. A GPU group: runs of one size and kind (at the size's standard budget, or a
    small batch stopping earlier) that share a GPU, as many as their share allows, longest first; the runs of a short last
    group get the GPU between them."""
    kinds = {}
    for r in rows:
        kinds.setdefault((r["size"], r["budget"] == P.BAND_BUDGET[r["size"]]), []).append(r)
    groups = []
    for rs in kinds.values():
        rs.sort(key=lambda r: -r["h"])
        per = round(1 / rs[0]["share"])
        for i in range(0, len(rs), per):
            g = rs[i:i + per]
            for r in g:
                r["job"]["share"] = r["share"] = 1 / len(g)
            groups.append(g)
    groups.sort(key=lambda g: -max(r["h"] for r in g))
    return [groups[i:i + GPUS] for i in range(0, len(groups), GPUS)]


def ladder(band, d, fkl=False):
    """(ledger path, the pods) of a band's ladder in state dir `d`; a pod: its tag, plan path, plan, GPUs, pool and
    ledger rows (one per run)."""
    stem, plans = (f"chess-fkl-{band}", f"{d}/plans") if fkl else (f"chess-{band}", f"{d}/plans_{band}")
    packed = pack(runs(band, fkl))
    ndedicated = -(-len(packed) // 2)  # the longer half on dedicated GPUs, the shorter half borrowing
    out = []
    for k, groups in enumerate(packed):
        tag, borrow, rs = f"{stem}-p{k}", k >= ndedicated, [r for g in groups for r in g]
        path = f"{plans}/{tag}.json"
        rows = [{"tag": tag, "run": r["name"], "size": r["size"], "B": r["p"] * 16, "lr": r["lr"], "budget": r["budget"], "borrow": borrow,
                 "plan": path, "deadline": DEADLINE, "gpus": len(groups), "share": round(r["share"], 3)} for r in rs]
        out.append({"tag": tag, "path": path, "plan": {"data": [f"chess_rlb_{band}full"], "jobs": [r["job"] for r in rs]},
                    "gpus": len(groups), "borrow": borrow, "rows": rows})
        print(f"{tag}: {len(groups)} GPUs, {len(rs):2d} runs, ~{max(r['h'] for r in rs):.0f} h, {'borrowing' if borrow else 'dedicated'}: "
              + " | ".join(f"{g[0]['size']}x{len(g)}" for g in groups))
    return (f"{d}/runs.json" if fkl else f"{d}/runs_{band}.json"), out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("band", help="b2, b3 or b4: the data chess_rlb_<band>full")
    ap.add_argument("--state-dir", required=True, help="where the plans and the ledger go; must exist")
    ap.add_argument("--code-ref", required=True, help="the commit of the main checkout the pods run")
    ap.add_argument("--fkl", action="store_true", help="the forward-KL students' ladder")
    ap.add_argument("--launch", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.state_dir):
        ap.error(f"--state-dir {a.state_dir} is not a directory")
    band = a.band.lower()
    ledger, packed = ladder(band, os.path.abspath(a.state_dir), a.fkl)
    print(f"{sum(len(pod['rows']) for pod in packed)} runs in {len(packed)} pods")
    if not a.launch:
        return
    if os.path.exists(ledger):
        sys.exit(f"{ledger} exists: this ladder was launched from this state dir")
    known = pods.known([pod["tag"] for pod in packed])
    if known:
        sys.exit(f"{' '.join(known)} were launched before (a supervisor state dir exists): this ladder was launched from another state dir")
    os.makedirs(os.path.dirname(packed[0]["path"]), exist_ok=True)
    for pod in packed:
        write_json(pod["path"], pod["plan"])
    write_json(ledger, {"band": band.upper(), "code": a.code_ref, "launched": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
                        "runs": [r for pod in packed for r in pod["rows"]]})
    failed = []
    for pod in packed:
        rc, line = pods.launch(pod["tag"], pod["path"], pod["gpus"], pod["borrow"], a.code_ref, DEADLINE)
        print(" ", line[:100])
        if rc:
            failed.append(pod["tag"])
    if failed:
        sys.exit(f"not submitted: {' '.join(failed)}. Their runs are in {ledger} and their plans written: launch them by hand")


if __name__ == "__main__":
    main()
