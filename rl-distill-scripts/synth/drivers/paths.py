"""Where the drivers find things.

SYNTH            rl-distill-scripts/synth of the checkout this file is in: its plans/ build the jobs, its
                 launch_synth_st.sh (LAUNCHER) starts the pods.
S3               the study's S3 root, env S3 as in launch_synth_st.sh and run_synth_st.sh: plans/<TAG>.json,
                 pods/<TAG>.COMPLETE, runs/<data>/rls/<run>/.
main_checkout()  the checkout launch_synth_st.sh starts supervisors from (that script's MAIN=); pods run `git archive
                 <CODE_REF>` of it.
supervisors()    the supervisors' state root, env SYNTH_SUPERVISORS or <main checkout>/.scale_train_supervisors: one dir
                 <TAG>-<UTC date> per launch, with launch.log, supervisor.out and the STOP file.
POD_USER         the user in pod names: scale_train/launch_st_job.py names the job <TAG>-<USER> (cut to 32 characters),
                 and the pod is <job name>-<suffix>.

Importing this module reads nothing: the launcher is read when main_checkout() is called (pods.supervisor, pods.cancel).
"""
import os
import re
import sys

SYNTH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAUNCHER = os.path.join(SYNTH, "launch_synth_st.sh")
S3 = os.environ.get("S3", "s3://scale-ml/genai/rl-distill/synth")
POD_USER = os.getenv("USER", "unknown")


def main_checkout():
    with open(LAUNCHER) as f:
        m = re.search(r"^MAIN=([^;\s]+)", f.read(), re.M)
    if not m:
        sys.exit(f"{LAUNCHER}: no MAIN= line")
    return m.group(1)


def supervisors():
    return os.environ.get("SYNTH_SUPERVISORS") or os.path.join(main_checkout(), ".scale_train_supervisors")
