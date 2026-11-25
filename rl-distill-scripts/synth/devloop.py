"""A dev pod's task loop (a pack.py job on a ScaleTrain pod): runs the tasks uploaded to <s3>/queue/ on the job's GPUs,
so a benchmark or a test of uncommitted code needs no new pod.

A task is <s3>/queue/<id>.tgz: a snapshot of this directory as synth/ and task.json {"cmd": shell command, "gpus": N}.
It runs once N of the job's GPUs are free (in id order), in the pack root (data/ and chess/bases/ as a pack job sees
them) with SYNTH = the snapshot's synth/ and CUDA_VISIBLE_DEVICES = its GPUs; its output is mirrored to
<s3>/logs/<id>.log every --sync-seconds and at its end, when <s3>/done/<id>.json ({"rc": ...}) is written (a task with
one is not run again: a relaunched pod resumes the queue). <s3>/kill/<id> ends a running task; <s3>/STOP ends the loop
once nothing runs.

    python devloop.py --s3 s3://scale-ml/genai/rl-distill/synth/dev/<tag>
"""

import argparse
import json
import os
import subprocess
import tarfile
import time


def aws(*args):
    return subprocess.run(["aws", "s3", *args, "--only-show-errors"]).returncode == 0


def ls(uri):
    out = subprocess.run(["aws", "s3", "ls", uri + "/"], capture_output=True, text=True).stdout
    return {line.split()[-1] for line in out.splitlines() if line.strip()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s3", required=True)
    ap.add_argument("--work", default="dev", help="the snapshots' directory (relative to the pack root)")
    ap.add_argument("--sync-seconds", type=int, default=20)
    a = ap.parse_args()
    free = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    running, synced = {}, 0.0  # id -> (process, its GPUs, log path)
    print(f"DEVLOOP {a.s3} gpus {free}", flush=True)
    while True:
        names = {d: ls(f"{a.s3}/{d}") for d in ("queue", "done", "kill")}
        stop = subprocess.run(["aws", "s3", "ls", f"{a.s3}/STOP"], capture_output=True).returncode == 0
        for tid in sorted(n[:-4] for n in names["queue"] if n.endswith(".tgz")):
            if tid in running or f"{tid}.json" in names["done"]:
                continue
            d = os.path.join(a.work, tid)
            if not os.path.exists(os.path.join(d, "task.json")):
                os.makedirs(d, exist_ok=True)
                aws("cp", f"{a.s3}/queue/{tid}.tgz", os.path.join(d, "task.tgz"))
                with tarfile.open(os.path.join(d, "task.tgz")) as t:
                    t.extractall(d)
            with open(os.path.join(d, "task.json")) as f:
                task = json.load(f)
            if task["gpus"] > len(free):
                break  # in id order: later tasks wait for this one
            gpus, free = free[:task["gpus"]], free[task["gpus"]:]
            log = os.path.join(d, "log")
            p = subprocess.Popen(["bash", "-c", task["cmd"]], stdout=open(log, "a"), stderr=subprocess.STDOUT, env={
                **os.environ, "SYNTH": os.path.abspath(os.path.join(d, "synth")), "CUDA_VISIBLE_DEVICES": ",".join(gpus)})
            running[tid] = (p, gpus, log)
            print(f"TASK_START {tid} gpus {gpus}: {task['cmd'][:200]}", flush=True)
        sync = time.time() - synced > a.sync_seconds
        for tid, (p, gpus, log) in list(running.items()):
            if tid in names["kill"] and p.poll() is None:
                subprocess.run(["pkill", "-TERM", "-P", str(p.pid)])
                p.terminate()
            rc = p.poll()
            if sync or rc is not None:
                aws("cp", log, f"{a.s3}/logs/{tid}.log")
            if rc is not None:
                subprocess.run(["aws", "s3", "cp", "-", f"{a.s3}/done/{tid}.json"], input=json.dumps({"rc": rc}).encode())
                free, _ = free + gpus, running.pop(tid)
                print(f"TASK_END {tid} rc={rc}", flush=True)
        if sync:
            synced = time.time()
        if stop and not running:
            break
        time.sleep(5)
    print("DEVLOOP_END", flush=True)
