"""The forward-KL start-point control on the devbox's GPUs: the 20m 5B chess base distilled into the 50m, 100m and 200m
5B bases with fkl.py, so that the bigger models start RL at the 20m's level. The students are
chess/bases/fkl20m_{50m,100m,200m}_5B on S3. Each stage prints its commands in order; --run runs those whose output
is not there yet (the S3 syncs always).

  fetch   the bases chess/bases/cot410noinj_{20m,50m,100m,200m}_5B@1875 to <work>/bases/<size>, and the band data dirs
          data/chess_rlb_b{1,2,3}full (24,800 RL train and 300 RL validation puzzles each) to <data>
  traces  one sample of the 20m per prompt (fkl_traces.py) to <work>/<traces>; the validation rows are the bands' 900
          validation prompts
  train   fkl.py, batch 64, 100 warmup steps, one run per student and peak lr, to <work>/<runs>/<name>
  eval    fkl_eval.py (pass@1..n, own-sample entropy and NLL per band) to <work>/<evals>/<tag>.json
  export  round 2: each student's picked run at step 5000 as a model dir, <work>/export/fkl20m_<size>_5B: the 5B base's
          files, the checkpoint as model.safetensors, and fkl.json (source base, run, step, traces)

Round 1 (traces_20m, runs, evals): 64,000 traces (21,334 / 21,333 / 21,333 of the B1 / B2 / B3 train prompts, seed 0, one
GPU, 60 GB cache); 1,000 steps, cosine to 10% of the peak lr, validation every 25 steps, a checkpoint every 50; peak lr =
the student's SFT peak lr (4e-3, 4e-3, 2e-3); evaluations: the four bases at n = 128, each run's every 100th checkpoint
at n = 32 and its last at n = 128.
Round 2, the lr sweep (traces_20m_320k, runs2, evals2): 320,000 traces (every train prompt of a band 4 times, and 7,467 /
7,467 / 7,466 of them a 5th time; seed 1, three GPUs, 48 GB cache each); 5,000 steps (one pass), cosine to 1%, validation
at steps 25 and 50 and every 100, a checkpoint every 500; peak lr 5e-4, 1e-3, 2e-3, 4e-3 (50m, 100m) and 2.5e-4, 5e-4,
1e-3, 2e-3 (200m); evaluations: each student's picked run at step 5000 at n = 128, and its run with the lowest final
validation KL at step 5000 at n = 128 and at every 500th step at n = 32.
PICKS are the exported runs.

A rerun samples other traces (the samples depend on the GPU count and the cache budget): to train on the published
ones, sync <S3>/fkl/traces_20m_b1b2b3_{64k,320k} (S3: drivers/paths.py) into <work>/<traces> instead of running the
traces stage. With --s3 the traces and the exported students are also uploaded under that root; under S3 itself that
overwrites the published traces and students. Uploads need write credentials (AWS_PROFILE=ml-worker), fkl.py W&B ones.
What ran, and where it differs from these commands: ledgers/README.md.

    python drivers/fkl_local.py train --round 2 --work WORK --data DATA                                  # prints 12 commands
    python drivers/fkl_local.py train --round 2 --work WORK --data DATA --gpus 1 1 3 3 4 4 6 6 6 --run
"""

import argparse
import collections
import json
import os
import queue
import shlex
import subprocess
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from drivers.paths import S3, SYNTH  # noqa: E402

SIZES = ("50m", "100m", "200m")  # the students; the teacher is the 20m
CHUNK = {"50m": 16, "100m": 8, "200m": 8}  # fkl.py --chunk (rows per forward): two or three runs shared an 80 GB GPU
ROUNDS = {
    1: {"traces": "traces_20m", "s3_traces": "traces_20m_b1b2b3_64k", "sample": ["--n-train", "64000"], "sample_gpus": 1,
        "runs": "runs", "name": "fkl_20m_to_{size}_b64_s1000_lr{lr}", "steps": 1000, "train": [],
        "lrs": {"50m": ("4e-3",), "100m": ("4e-3",), "200m": ("2e-3",)},
        "evals": "evals", "eval_every": 100, "eval": [], "eval_env": ""},
    2: {"traces": "traces_20m_320k", "s3_traces": "traces_20m_b1b2b3_320k",
        "sample": ["--n-train", "320000", "--seed", "1", "--gpus", "3", "--mem-gb", "48"], "sample_gpus": 3,
        "runs": "runs2", "name": "fkl2_20m_to_{size}_b64_s5000_lr{lr}", "steps": 5000,
        "train": ["--min-lr-frac", "0.01", "--steps", "5000", "--val-every", "100", "--val-at", "25", "50", "--save-every", "500"],
        "lrs": {"50m": ("5e-4", "1e-3", "2e-3", "4e-3"), "100m": ("5e-4", "1e-3", "2e-3", "4e-3"),
                "200m": ("2.5e-4", "5e-4", "1e-3", "2e-3")},
        # 48 GB with expandable segments: 60 GB fragments and runs out of memory next to other users' processes
        "evals": "evals2", "eval_every": 500, "eval": ["--mem-gb", "48"],
        "eval_env": "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "},
}
# The exported run's peak lr per student: the lowest final validation KL among the size's three lower rates (the highest
# rate is in the sweep for comparison only).
PICKS = {"50m": "2e-3", "100m": "2e-3", "200m": "1e-3"}

Job = collections.namedtuple("Job", "name done cmd")  # done: the file a finished job leaves (None: always run)


def py(script, *args):
    return shlex.join([sys.executable, script, *map(str, args)])


def base(a, size):
    return os.path.join(a.work, "bases", size)


def bands(a):
    return [os.path.join(a.data, f"chess_rlb_b{k}full") for k in (1, 2, 3)]


def run_dir(a, r, size, lr):
    return os.path.join(a.work, ROUNDS[r]["runs"], ROUNDS[r]["name"].format(size=size, lr=lr))


def sync(name, src, dst, after=None):
    """An S3 sync, run every time; after: only once this file is there (a stage's last output: a failed stage uploads nothing)."""
    return Job(name, None, (f"test -e {shlex.quote(after)} && " if after else "") + shlex.join(["aws", "s3", "sync", "--only-show-errors", src, dst]))


def fetch(a):
    return [sync(f"fetch_{s}", f"{S3}/chess/bases/cot410noinj_{s}_5B@1875/", base(a, s) + "/") for s in ("20m", *SIZES)] + \
        [sync(f"fetch_{os.path.basename(d)}", f"{S3}/data/{os.path.basename(d)}/", d + "/") for d in bands(a)]


def traces(a):
    r = ROUNDS[a.round]
    out = os.path.join(a.work, r["traces"])
    jobs = [Job(r["traces"], os.path.join(out, "meta.json"),
                py("fkl_traces.py", "--teacher", base(a, "20m"), "--data", *bands(a), *r["sample"], "--out", out))]
    return jobs + ([sync(f"upload_{r['traces']}", out, f"{a.s3}/fkl/{r['s3_traces']}/", after=jobs[0].done)] if a.s3 else [])


def train(a):
    r = ROUNDS[a.round]
    jobs = []
    for size in SIZES:
        for lr in r["lrs"][size]:
            out = run_dir(a, a.round, size, lr)
            name = os.path.basename(out)
            jobs.append(Job(name, os.path.join(out, "DONE"), py(
                "fkl.py", "--traces", os.path.join(a.work, r["traces"]), "--teacher", base(a, "20m"), "--student", base(a, size),
                "--lr", lr, *r["train"], "--chunk", CHUNK[size], "--out", out, "--wandb-project", "synth-chess-fkl",
                "--wandb-id", name)))
    return jobs


def final_kl(run):
    with open(os.path.join(run, "val.jsonl")) as f:
        return json.loads(f.readlines()[-1])["fkl"]


def lowest_kl(a, size):
    """The peak lr of the size's finished round-2 run with the lowest final validation KL."""
    finished = [lr for lr in ROUNDS[2]["lrs"][size] if os.path.exists(os.path.join(run_dir(a, 2, size, lr), "DONE"))]
    if not finished:
        sys.exit(f"no finished round-2 run of the {size} under {a.work}: its evaluations follow the train stage")
    return min(finished, key=lambda lr: final_kl(run_dir(a, 2, size, lr)))


def eval_job(a, tag, model, n):
    r = ROUNDS[a.round]
    out = os.path.join(a.work, r["evals"], f"{tag}.json")
    return Job(f"eval_{tag}", out, r["eval_env"] + py("fkl_eval.py", *model, "--data", *bands(a), "--n", n, *r["eval"], "--out", out))


def evals(a):
    r = ROUNDS[a.round]
    last = lambda run: eval_job(a, f"{os.path.basename(run)}@{r['steps']}_n128", ["--run", run, "--step", r["steps"]], 128)
    curve = lambda run: [eval_job(a, f"{os.path.basename(run)}@{step}_n32", ["--run", run, "--step", step], 32)
                         for step in range(r["eval_every"], r["steps"], r["eval_every"])]
    if a.round == 1:
        jobs = [eval_job(a, f"base_{s}", ["--model", base(a, s)], 128) for s in ("20m", *SIZES)]
        for size in SIZES:
            run = run_dir(a, 1, size, r["lrs"][size][0])
            jobs += [last(run)] + curve(run)
        return jobs
    jobs = []
    for size in SIZES:
        pick, best = PICKS[size], lowest_kl(a, size)
        jobs += [last(run_dir(a, 2, size, pick))] + ([last(run_dir(a, 2, size, best))] if best != pick else [])
        jobs += curve(run_dir(a, 2, size, best))
    return jobs


def export(a):
    assert a.round == 2, "the students are round 2's"
    jobs = []
    for size in SIZES:
        run, name = run_dir(a, 2, size, PICKS[size]), f"fkl20m_{size}_5B"
        out = os.path.join(a.work, "export", name)
        about = {"source_base": f"chess/bases/cot410noinj_{size}_5B@1875", "distilled_from": "chess/bases/cot410noinj_20m_5B@1875",
                 "run": os.path.basename(run), "step": 5000, "traces": f"{a.s3 or S3}/fkl/{ROUNDS[2]['s3_traces']}"}
        q = shlex.quote
        jobs.append(Job(f"export_{name}", os.path.join(out, "fkl.json"), (  # written last
            f"mkdir -p {q(out)} && cp {q(base(a, size))}/* {q(out)}/ && "
            f"cp {q(os.path.join(run, 'ckpt', '5000.safetensors'))} {q(os.path.join(out, 'model.safetensors'))} && "
            f"printf '%s\\n' {q(json.dumps(about))} > {q(os.path.join(out, 'fkl.json'))}")))
        if a.s3:
            jobs.append(sync(f"upload_{name}", out, f"{a.s3}/chess/bases/{name}/", after=os.path.join(out, "fkl.json")))
    return jobs


STAGES = {"fetch": fetch, "traces": traces, "train": train, "eval": evals, "export": export}


def slots(a):
    """CUDA_VISIBLE_DEVICES of each worker: the stage's jobs run in order, one at a time per worker."""
    if a.stage in ("fetch", "export"):
        return [""]
    if a.stage == "traces":  # one job on several GPUs
        k = ROUNDS[a.round]["sample_gpus"]
        gpus = list(dict.fromkeys(a.gpus))[:k]
        assert len(gpus) == k, f"round {a.round} samples its traces on {k} GPU(s): --gpus must list that many"
        return [",".join(gpus)]
    assert a.gpus, "--gpus"
    return a.gpus


def run(jobs, workers, logs):
    """Runs the unfinished jobs in order from the synth folder, each worker (its CUDA_VISIBLE_DEVICES) one at a time; a
    job's output goes to <logs>/<name>.log."""
    os.makedirs(logs, exist_ok=True)
    todo = queue.SimpleQueue()
    for job in jobs:
        if job.done and os.path.exists(job.done):
            print(f"{job.name}: done already", flush=True)
        else:
            todo.put(job)

    def work(gpus):
        while True:
            try:
                job = todo.get_nowait()
            except queue.Empty:
                return
            with open(os.path.join(logs, f"{job.name}.log"), "w") as log:
                code = subprocess.run(job.cmd, shell=True, cwd=SYNTH, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpus},
                                      stdout=log, stderr=subprocess.STDOUT).returncode
            print(f"{job.name}: exit {code} (GPU {gpus or 'none'})", flush=True)

    threads = [threading.Thread(target=work, args=(gpus,)) for gpus in workers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--round", type=int, choices=(1, 2), default=2)
    ap.add_argument("--work", required=True, help="local dir of the bases, traces, runs, evaluations, exports and logs")
    ap.add_argument("--data", required=True, help="dir of the band data dirs chess_rlb_b{1,2,3}full")
    ap.add_argument("--s3", help="also upload the traces (traces) and the students (export) under this root")
    ap.add_argument("--gpus", nargs="+", default=[], help="with --run: a worker per GPU listed (twice: two jobs share it)")
    ap.add_argument("--run", action="store_true", help="run the commands (default: print them)")
    return ap


def main():
    a = parser().parse_args()
    jobs = STAGES[a.stage](a)
    if a.run:
        run(jobs, slots(a), os.path.join(a.work, "logs"))
    else:
        print(f"cd {shlex.quote(SYNTH)}")
        print("\n".join(job.cmd for job in jobs))


if __name__ == "__main__":
    main()
