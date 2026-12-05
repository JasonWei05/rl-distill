"""Driver of the even-validation sweep (plans/rl_scale_plan.py: ev_jobs): one pass per call, repeated by a loop. Every job
is a GPUS-GPU pod running a pack.py plan of packed runs, submitted to both capacity pools; racer.py cancels the copy
that starts second. A pass:

1. pods: a copy is done when ${S3}/pods/<tag>.COMPLETE exists and cancelled when racer.py decided against it
   (race_decisions.json). A copy whose submission failed, or whose supervisor is gone, gives its unfinished runs back to
   the queue only when its twin is not active. A queued copy without an active twin gets one on the other pool after
   TWIN_AFTER seconds, unless that pool failed a submission within 30 min.
2. seed 1: per size and target budget (rl_scale_plan.EV_AT) the seed-0 cells that validate within TOL doublings of it
   take part; the budget is final once each has validated there or ended before it; the cells within NEAR of a final
   budget's best are flagged. A flagged cell's seed-1 run goes to twice the last budget that flagged it (at least
   MIN_BUDGET, at most its cell's budget); a finished seed-1 run flagged beyond that has its COMPLETE.json moved aside on
   S3 (COMPLETE_<old budget>.json) and its continuation (the same run dir, resumed from ckpt.pt) is queued.
3. fill: every queued run starts now, packed into pods with no waiting inside them (pack_now), each pod submitted to
   both pools. A queue of seed-1 runs only is held until it fills HOLD_GPUS GPUs or its oldest run has waited HOLD_MIN
   minutes (the flags come in a few per pass), unless every seed-0 run has ended.

State dir (--state-dir): driver_state.json (pods, queue, flagged cells, seed-1 budgets, pool failure times; written
whole, tmp + rename, at the end of a pass), plans/<tag>.json, cache/ (<run>/best.json and COMPLETE.json of the sweep's
runs, synced from S3 at the start of a pass), driver.log, status.txt, race_decisions.json (racer.py's) and DONE, touched
when seed 0 and every seed-1 run are complete. --init starts a sweep: an empty state with every seed-0 run that is not
complete on S3 queued.

    python drivers/ev_sweep.py --state-dir DIR --code-ref SHA [--init] [--launch]     # one pass
    setsid nohup python drivers/racer.py --state-dir DIR --launch >> DIR/racer.out 2>&1 &
    while [ ! -f DIR/DONE ]; do                                            # the loop, started with setsid
      timeout 1500 python drivers/ev_sweep.py --state-dir DIR --code-ref SHA --launch >> DIR/driver.out 2>&1; sleep 600
    done

Without --launch a pass runs no command and writes nothing: from the state file and the cache as they are it prints the
cells it would flag, the seed-1 runs it would continue (moving their COMPLETE.json aside) and the pods it would submit.
It does not refresh the pods' states (step 1 asks S3, kubectl and tmux), so it shows no twins and no requeued runs;
before a first --init --launch the cache is empty and every seed-0 run counts as not complete.

Pod tags are <PREFIX><n>, n counting from 0 in the state file. A pass, dry or not, stops before it does anything when
a tag at or beyond the state's n has a supervisor state dir: the launcher would replace that supervisor while its job
runs on. That is a state file behind its pods (a pass that died after submitting) or a second sweep under the same
PREFIX.

The pods run --code-ref; the jobs are built by this checkout's rl_scale_plan.py, so the ref's fastrl.py must know every
flag ev_job emits. What this driver launched: ledgers/README.md (sweep2).
"""
import argparse
import glob
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from drivers import paths, pods  # noqa: E402
from files import read_json, write_json  # noqa: E402
from plans import rl_scale_plan as P  # noqa: E402

CACHE = None  # <state dir>/cache, set by run_pass: <run>/best.json and COMPLETE.json of the sweep's runs
RUNS = f"{paths.S3}/runs/{P.DATA}/rls"
PREFIX, GPUS, DEADLINE, TWIN_AFTER = "chess-swp", 4, 120, 120  # pod tags <PREFIX><n>; GPUs and deadline hours of a pod; seconds
NEAR, TOL, MIN_BUDGET = 0.015, 0.125, 2 ** 16
HOLD_GPUS, HOLD_MIN = 3.5, 45
# restarted from scratch after a bad GPU; W&B refuses a deleted run's id, so theirs end in -r2
RESTARTED = ("20m_5B_B1_b32x4_n16_lr8e-05_s0_ev", "20m_5B_B1_b32x4_n16_lr0.000113_s0_ev")
# rollouts/s alone on an H100 (--fast, 32 validation samples; 20m: B2 band ladder, 50m: B1 5B ladder; batch 16 guessed)
ALONE = {"20m": {1: 25, 2: 44, 4: 63, 8: 82, 16: 98, 32: 113, 64: 122, 128: 122, 256: 129},
         "50m": {1: 15, 2: 26, 4: 41, 8: 61, 16: 73, 32: 70, 64: 68, 128: 66, 256: 71}}
# packed / alone throughput per run at its share (B3 band ladder packed vs B2 alone; batch 16 and the 20m's quarter shares guessed)
RATIO = {"20m": {1: 0.6, 2: 0.7, 4: 0.77, 8: 0.6, 16: 0.57, 32: 0.6, 64: 0.6, 128: 0.6, 256: 0.6},
         "50m": {1: 0.6, 2: 0.72, 4: 0.72, 8: 0.63, 16: 1.0, 32: 1.0, 64: 1.0, 128: 1.0, 256: 1.0}}
now = time.time


def sh(cmd, **env):
    return subprocess.run(cmd, capture_output=True, text=True, env=pods.env(**env))


def parts(name):
    """(size, prompts per update, lr) of a run name."""
    return name.split("_")[0], int(name.split("_b")[1].split("x")[0]), float(name.split("_lr")[1].split("_")[0])


def info(job):
    """An ev_job's facts and its estimated wall hours when packed."""
    c, name = job["cmds"][0], job["run"].rsplit("/", 1)[1]
    size, p, _ = parts(name)
    budget = int(c[c.index("--val-rollouts") + 1])
    return {"name": name, "size": size, "p": p, "B": 16 * p, "lr": float(c[c.index("--lr") + 1]), "seed": int(c[c.index("--seed") + 1]),
            "budget": budget, "share": job["share"], "h": budget / (ALONE[size][p] * RATIO[size][p]) / 3600}


def schedule(job):
    """The rollout counts an ev_job validates at."""
    c = job["cmds"][0]
    return [int(x) for x in c[c.index("--val-at") + 1:c.index("--val-n")]] + [int(c[c.index("--val-rollouts") + 1])]


def hist(name, p):
    """rollouts -> validation pass@1 of a run, from its cached best.json."""
    f = f"{CACHE}/{name}/best.json"
    return {k * P.MINIBATCHES * P.N * p: v for k, v in read_json(f)["history"]} if os.path.exists(f) else {}


def complete(name):
    return os.path.exists(f"{CACHE}/{name}/COMPLETE.json")


def need_budget(p, t):
    """A seed-1 run's budget when its cell is flagged at t rollouts: the power of two at or above 2t, within
    [MIN_BUDGET, the cell's budget]."""
    return min(P.ev_budget(p), max(MIN_BUDGET, 2 ** math.ceil(math.log2(2 * t))))


def row(name, budget, start):
    """A queued run's job and its estimated remaining wall hours (from `start` rollouts)."""
    size, p, lr = parts(name)
    j = P.ev_job(size, p, lr, int(name.split("_s")[-1].split("_")[0]), budget)
    if name in RESTARTED:
        c = j["cmds"][0]
        c[c.index("--wandb-id") + 1] = f"rls-{name}-r2"
    r = {**info(j), "job": j}
    r["h"] *= max(0.02, (budget - start) / budget)
    return r


def simulate(jobs, gpus=GPUS):
    """pack.py on a `gpus`-GPU pod: plan order (longest first), each job onto the fullest GPU with room; returns the
    makespan in hours."""
    free, t, run, queue = [1.0] * gpus, 0.0, [], sorted(jobs, key=lambda j: -j["h"])
    while queue or run:
        for j in list(queue):
            g = sorted((g for g in range(gpus) if free[g] + 1e-9 >= j["share"]), key=lambda g: free[g])
            if g:
                free[g[0]] -= j["share"]
                run.append((t + j["h"], g[0], j))
                queue.remove(j)
        run.sort(key=lambda x: x[0])
        t, g, j = run.pop(0)
        free[g] += j["share"]
    return t


def pack_now(rows):
    """GPUS-GPU pods in which every run starts at once (pack.py's placement: plan order, longest first, fullest GPU with
    room); runs of like length share a pod."""
    out = []
    for r in sorted(rows, key=lambda r: -r["h"]):
        for pod in out:
            g = sorted((g for g in range(GPUS) if pod["free"][g] + 1e-9 >= r["share"]), key=lambda g: pod["free"][g])
            if g:
                pod["free"][g[0]] -= r["share"]
                pod["rows"].append(r)
                break
        else:
            out.append({"free": [1.0] * GPUS, "rows": [r]})
            out[-1]["free"][0] -= r["share"]
    return [pod["rows"] for pod in out]


def new_state():
    """A sweep with nothing launched: every seed-0 run that is not complete (in the cache) queued to its budget."""
    queue = {i["name"]: {"budget": i["budget"], "since": now()} for i in map(info, P.ev_jobs(0)) if not complete(i["name"])}
    return {"n": 0, "pods": {}, "queue": queue, "flagged": {}, "seed1": {}}


def logger(d, launch):
    """The pass's log: lines into <d>/driver.log, or printed on a dry run."""
    return (lambda m: pods.log(f"{d}/driver.log", m)) if launch else print


def submit(st, d, code_ref, rows, borrow, twin_of=None, launch=True):
    """Launch one pod running `rows` on borrowed or dedicated capacity and record it in st["pods"]; twin_of: the tag of
    the copy on the other pool. Without `launch` the pod is recorded in `st` only."""
    tag = f"{PREFIX}{st['n']}"
    st["n"] += 1
    plan, out = f"{d}/plans/{tag}.json", "not submitted: a dry run"
    if launch:
        os.makedirs(f"{d}/plans", exist_ok=True)
        write_json(plan, {"data": [P.DATA], "jobs": [r["job"] for r in rows]})
        out = pods.launch(tag, plan, GPUS, borrow, code_ref, DEADLINE)[1]
    st["pods"][tag] = {"plan": plan, "borrow": borrow, "submitted": now(), "queued_since": now(), "state": "queued",
                       "runs": {r["name"]: r["budget"] for r in rows}, "h": round(simulate(rows), 1), "twin": twin_of}
    if twin_of:
        st["pods"][twin_of]["twin"] = tag
    logger(d, launch)(f"submit {tag} ({'borrowing' if borrow else 'dedicated'}, {len(rows)} runs, ~{st['pods'][tag]['h']} h"
                      f"{', twin of ' + twin_of if twin_of else ''}): {out[:90]}")
    return tag


def pool_ok(st, borrow, secs=1800):
    """Whether the pool's last failed submission is at least `secs` old."""
    return now() - st.get("fails", {}).get("borrowing" if borrow else "dedicated", 0) >= secs


def requeue(st, pd):
    for n, b in pd["runs"].items():
        if not complete(n):
            st["queue"][n] = {"budget": b, "since": now()}


def pods_pass(st, d, code_ref):
    """Update every active copy's state (module docstring, 1)."""
    log = lambda m: pods.log(f"{d}/driver.log", m)
    dec = read_json(f"{d}/race_decisions.json") if os.path.exists(f"{d}/race_decisions.json") else {}  # loser -> winner
    act = lambda t: bool(t) and t in st["pods"] and st["pods"][t]["state"] in ("queued", "running") and t not in dec
    up = pods.running()
    for tag, pd in list(st["pods"].items()):
        if pd["state"] in ("done", "cancelled", "dead", "failed"):
            continue
        if tag in dec:
            pd["state"] = "cancelled"
            log(f"{tag} cancelled by the race ({dec[tag]} started first)")
            continue
        if sh(["aws", "s3", "ls", f"{paths.S3}/pods/{tag}.COMPLETE"]).returncode == 0:
            pd["state"] = "done"
            log(f"{tag} complete")
            continue
        job = pods.supervisor(tag)[0]
        if tag in up:
            if pd["state"] != "running":
                log(f"{tag} running ({job})")
            pd["state"], pd["queued_since"] = "running", None
            continue
        alive, twin_up, pool = pods.alive(tag), act(pd.get("twin")), "borrowing" if pd["borrow"] else "dedicated"
        if not alive and not job and now() - pd["submitted"] > 120:  # the submission itself failed (e.g. Train Service 500)
            pd["state"] = "failed"
            st.setdefault("fails", {})[pool] = now()
            log(f"{tag} submission failed on {pool}" + ("" if twin_up else ": its runs go back to the queue"))
            if not twin_up:
                requeue(st, pd)
            continue
        if not alive and now() - pd["submitted"] > 900:
            pd["state"] = "dead"
            log(f"{tag} supervisor gone without completing" + ("" if twin_up else ": its unfinished runs go back to the queue"))
            if not twin_up:
                requeue(st, pd)
            continue
        pd["state"], pd["queued_since"] = "queued", pd["queued_since"] or now()
        if job and not twin_up and now() - pd["queued_since"] > TWIN_AFTER and pool_ok(st, not pd["borrow"]):
            rows = [row(n, b, max(hist(n, parts(n)[1]) or [0])) for n, b in pd["runs"].items() if not complete(n)]
            if rows:
                submit(st, d, code_ref, sorted(rows, key=lambda r: -r["h"]), not pd["borrow"], twin_of=tag)


def cells():
    """name -> every seed-0 cell: its facts (info), validation schedule, scores so far, whether it ended."""
    out = {}
    for j in P.ev_jobs(0):
        i = info(j)
        h = hist(i["name"], i["p"])
        out[i["name"]] = {**i, "sched": schedule(j), "hist": h, "ended": complete(i["name"]), "last": max(h) if h else 0}
    return out


def flag(mine, flagged):
    """Seed-1 picks among one size's seed-0 cells `mine`: flagged[name] becomes the last final budget at which the cell is
    within NEAR of the best. Returns the number of final budgets and the cells flagged for the first time as (name,
    budget, score, the budget's best)."""
    nfinal, new = 0, []
    for t in P.EV_AT:
        scores, final = {}, True
        for n, c in mine.items():
            v = min(c["sched"], key=lambda v: abs(math.log2(v / t)))
            if abs(math.log2(v / t)) > TOL:
                continue
            if v in c["hist"]:
                scores[n] = c["hist"][v]
            elif not (c["ended"] and c["last"] < v):
                final = False
        if not final or not scores:
            continue
        nfinal += 1
        best = max(scores.values())
        for n, sc in scores.items():
            if sc >= best - NEAR and flagged.get(n, 0) < t:
                if n not in flagged:
                    new.append((n, t, sc, best))
                flagged[n] = t
    return nfinal, new


def seed1_pass(st, d, launch=True):
    """Flag cells, then queue each flagged cell's seed-1 run or continuation (module docstring, 2). Returns the status
    lines, the number of seed-1 runs still running to an old budget, and whether every seed-0 run ended. Without
    `launch` no marker is moved, on S3 or in the cache."""
    log = logger(d, launch)
    lines, all0 = [], cells()
    for size in P.EV_LRS:
        mine = {n: c for n, c in all0.items() if c["size"] == size}
        nfinal, new = flag(mine, st["flagged"])
        for n, t, sc, best in new:
            log(f"flag {n} at {t} rollouts ({100 * sc:.1f} vs best {100 * best:.1f})")
        lines.append(f"{size}: {sum(c['ended'] for c in mine.values())}/{len(mine)} seed-0 runs done, {nfinal}/{len(P.EV_AT)} budgets "
                     f"final, {sum(1 for n in st['flagged'] if n.startswith(size))} cells flagged for seed 1")
    waiting = 0
    for n0, t in st["flagged"].items():
        n1, need = n0.replace("_s0_ev", "_s1_ev"), need_budget(parts(n0)[1], t)
        have = st["seed1"].get(n1, 0)
        if need <= have or st["queue"].get(n1, {}).get("budget", 0) >= need:
            continue
        if have:
            if not complete(n1):  # still running to its old budget
                waiting += 1
                continue
            if launch:
                if sh(["aws", "s3", "mv", f"{RUNS}/{n1}/COMPLETE.json", f"{RUNS}/{n1}/COMPLETE_{have}.json", "--only-show-errors"],
                      AWS_PROFILE="ml-worker").returncode:  # the instance role cannot delete on S3
                    log(f"could not move {n1}/COMPLETE.json aside")
                    continue
                os.remove(f"{CACHE}/{n1}/COMPLETE.json")
            log(f"continue {n1}: {have} -> {need} rollouts")
        st["queue"][n1] = {"budget": need, "since": now()}
        st["seed1"][n1] = need
    return lines, waiting, all(c["ended"] for c in all0.values())


def fill(st, d, code_ref, done0=False, launch=True):
    """Every queued run starts now: packed into pods with no waiting inside them, each submitted to both pools (a pool that
    failed a submission within 30 min is skipped; the pass that finds a copy queued adds its twin later). done0: every
    seed-0 run has ended, so no more seed-1 flags will come."""
    if not st["queue"]:
        return
    rows = [row(n, q["budget"], max(hist(n, parts(n)[1]) or [0])) for n, q in st["queue"].items()]
    shares, oldest = sum(r["share"] for r in rows), min(q["since"] for q in st["queue"].values())
    if not any("_s0_" in n for n in st["queue"]) and not done0 and shares < HOLD_GPUS and now() - oldest < HOLD_MIN * 60:
        return  # seed-1 flags come in a few per pass: hold them until they nearly fill a pod (or have waited HOLD_MIN)
    ok = [b for b in (False, True) if pool_ok(st, b)]
    if not ok:  # both pools failed within 30 min: back off (each submission retry is ~11 API calls)
        return
    for pod in pack_now(rows):
        pod = sorted(pod, key=lambda r: -r["h"])
        first = submit(st, d, code_ref, pod, borrow=ok[0], launch=launch)
        if len(ok) == 2:
            submit(st, d, code_ref, pod, borrow=True, twin_of=first, launch=launch)
        for r in pod:
            del st["queue"][r["name"]]


def ahead(n):
    """The supervisor state dirs of the tags <PREFIX><k>, k >= n: pods a state whose next tag is n does not know."""
    ks = {x: os.path.basename(x)[len(PREFIX):-9] for x in glob.glob(os.path.join(paths.supervisors(), PREFIX + "[0-9]*-" + "[0-9]" * 8))}
    return sorted(x for x, k in ks.items() if k.isdigit() and int(k) >= n)


def run_pass(d, code_ref, init, launch):
    """One pass over the state in `d`; without `launch` a dry run (module docstring)."""
    global CACHE
    state, CACHE = f"{d}/driver_state.json", f"{d}/cache"
    if init == os.path.exists(state):
        sys.exit(f"{state} exists: a sweep is recorded here, run without --init" if init else
                 f"no {state}: --state-dir is not a sweep's state dir (--init starts a sweep there)")
    st = {"n": 0} if init else read_json(state)
    known = ahead(st["n"])
    if known:  # before the pass moves a marker or submits a pod
        sys.exit(f"the next tag is {PREFIX}{st['n']}, but {len(known)} of the tags from it on were launched ({known[0]}): the state in "
                 f"{d} is behind its pods, or another sweep uses the tags {PREFIX}<n>")
    if launch:
        os.makedirs(CACHE, exist_ok=True)
        sh(["aws", "s3", "sync", RUNS, CACHE, "--only-show-errors", "--exclude", "*", "--include", "*_ev/best.json", "--include", "*_ev/COMPLETE.json"])
    if init:
        st = new_state()
    if launch:
        pods_pass(st, d, code_ref)
    lines, waiting, done0 = seed1_pass(st, d, launch)
    fill(st, d, code_ref, done0, launch)
    active = {t: pd for t, pd in st["pods"].items() if pd["state"] in ("queued", "running")}
    lines.append(f"seed 1: {len(st['seed1'])} runs planned, {sum(complete(n) for n in st['seed1'])} complete, {waiting} waiting to continue")
    lines.append(f"queue: {len(st['queue'])} runs; jobs active {len(active)}: " +
                 ", ".join(f"{t} {pd['state']} {'borrowing' if pd['borrow'] else 'dedicated'} {len(pd['runs'])} runs" for t, pd in active.items()))
    if not launch:
        print("\n".join(lines))
        return
    write_json(state, st)  # whole: racer.py and the page read it while a pass runs
    with open(f"{d}/status.txt", "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M UTC\n", time.gmtime()) + "\n".join(lines) + "\n")
    if done0 and not st["queue"] and not active and not waiting and all(complete(n) for n in st["seed1"]):
        pods.log(f"{d}/driver.log", "seed 0 and seed 1 complete: done")
        open(f"{d}/DONE", "w").close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dir", required=True, help="the sweep's state dir (driver_state.json, plans/, logs); must exist")
    ap.add_argument("--code-ref", required=True, help="the commit of the main checkout the pods run")
    ap.add_argument("--init", action="store_true", help="start a sweep: the state dir has no driver_state.json yet")
    ap.add_argument("--launch", action="store_true", help="submit, move and write (default: print what the pass would do)")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.state_dir):
        ap.error(f"--state-dir {a.state_dir} is not a directory")
    run_pass(os.path.abspath(a.state_dir), a.code_ref, a.init, a.launch)


if __name__ == "__main__":
    main()
