"""A supervised ScaleTrain pod as the drivers see it: launch_synth_st.sh starts it under a supervisor (tmux session
rl-<TAG>, state dir <SUPERVISORS>/<TAG>-<UTC date>), the supervisor's logs say whether the job was submitted and when it
started, kubectl whether the pod runs, and a cancel stops the supervisor and then the job by id."""
import glob
import os
import re
import subprocess
import time

from drivers import paths


def env(**more):
    """The environment of kubectl and S3 reads: this process's as it is at the call, without AWS_PROFILE (they use the
    instance role), with `more` set."""
    return {**{k: v for k, v in os.environ.items() if k != "AWS_PROFILE"}, **more}


def log(path, message):
    """Append a UTC-stamped line to a driver's log."""
    with open(path, "a") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + message + "\n")


def launch(tag, plan, gpus, borrow, code_ref, deadline=None):
    """Upload `plan` and start pod `tag` on `gpus` GPUs under a supervisor (this checkout's launch_synth_st.sh). borrow:
    borrowed (preemptible) or dedicated capacity; deadline: the job's hours (the launcher's default when None). The pod
    runs `code_ref` of the main checkout, which must know every flag in the plan. Returns (exit status, last output
    line) of the launcher: it fails when the tag's COMPLETE marker exists or the plan cannot be uploaded, and then no
    supervisor was started. A tag whose supervisor is up is not launched (status 1): the launcher would replace the tmux
    session and submit a second job while the first runs on, unsupervised."""
    if alive(tag):
        return 1, f"rl-{tag} is up: not launched again"
    launcher = {**os.environ, "CODE_REF": code_ref, "TAG": tag, "GPUS": str(gpus), "PLAN": os.path.abspath(plan),
                "ALLOW_BORROWING": "true" if borrow else "false"}
    launcher.pop("ADOPT_JOB_ID", None)  # the launcher's, for one tag launched by hand: a driver's tags must not all adopt one job
    if deadline:
        launcher["DEADLINE_HOURS"] = str(deadline)
    r = subprocess.run(["bash", paths.LAUNCHER], env=launcher, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return r.returncode, (r.stdout.strip().splitlines() or [""])[-1]


def supervisor(tag):
    """(job id, time of the first IN_PROGRESS status, last status, state dir) of the newest launch of `tag`, each None
    when not there yet: the dir once launch_synth_st.sh has uploaded the plan, the job id once the job is submitted."""
    d = sorted(glob.glob(os.path.join(paths.supervisors(), f"{tag}-" + "[0-9]" * 8)))
    if not d:
        return None, None, None, None
    txt = ""
    for name in ("launch.log", "supervisor.out"):
        if os.path.exists(os.path.join(d[-1], name)):
            with open(os.path.join(d[-1], name)) as f:
                txt += f.read()
    job = (re.findall(r"job_id=(job_[a-z0-9]+)", txt) or [None])[-1]
    first = next((line[:26] for line in txt.splitlines() if "status=IN_PROGRESS" in line), None)
    return job, first, (re.findall(r"status=([A-Z_]+)", txt) or [None])[-1], d[-1]


def known(tags):
    """Those of `tags` that were launched before: a supervisor state dir of theirs exists. The launcher would replace such
    a tag's supervisor, or clear the STOP file of one that was cancelled and submit its job again."""
    return [t for t in tags if supervisor(t)[3]]


def alive(tag):
    """Whether the pod's supervisor (tmux session rl-<tag>) is up."""
    return subprocess.run(["tmux", "has-session", "-t", f"=rl-{tag}"], capture_output=True).returncode == 0


def running():
    """The tags of this user's pods that kubectl shows Running."""
    out = subprocess.run(["kubectl", "get", "pods", "-n", "train", "--no-headers"], capture_output=True, text=True, env=env()).stdout
    rows = [line.split() for line in out.splitlines()]
    names = [r[0] for r in rows if len(r) > 2 and r[2] == "Running"]
    return {m.group(1) for m in (re.match(rf"(.+?)-{re.escape(paths.POD_USER)}(-|$)", n) for n in names) if m}


def cancel(tag, job, d):
    """Stop the supervisor of `tag` (the STOP file in its state dir `d`, then its tmux session) and cancel its job by id;
    True if ScaleTrain confirmed the cancel."""
    open(os.path.join(d, "STOP"), "w").close()
    subprocess.run(["tmux", "kill-session", "-t", f"=rl-{tag}"], capture_output=True)
    out = subprocess.run(["scale-train", "cancel", "job", job], capture_output=True, text=True, cwd=paths.main_checkout()).stdout
    return "Result: True" in out


def copy_run(src, dst):
    """Copy the S3 run dir `src` to `dst` (both relative to the S3 root) for a run that resumes it: without the
    completion marker, W&B files, log and validation checkpoints. With the ml-worker profile: the instance role cannot
    write the study's S3 root."""
    subprocess.run(["aws", "s3", "sync", "--only-show-errors", f"{paths.S3}/{src}", f"{paths.S3}/{dst}",
                    "--exclude", "COMPLETE.json", "--exclude", "wandb/*", "--exclude", "job.log", "--exclude", "ckpts/*"],
                   env=env(AWS_PROFILE="ml-worker"), check=True)
