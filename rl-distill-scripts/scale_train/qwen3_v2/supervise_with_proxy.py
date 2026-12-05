"""Run supervise_borrowing_job.py with persistent SDK status reads and read-only pod access.

The stock supervisor shells out to `scale-train` and `kubectl` for every observation. This entry point takes the same command
line, replaces the supervisor's job-status, pod-name, pod-log and S3-JSON readers with the ScaleTrain SDK, the kubectl proxy
(kube_read.py) and one boto3 client, then runs its main(). Run it with the interpreter that has the ScaleTrain SDK
(plan_dirs.SDK_PYTHON)."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import boto3
from botocore.config import Config

from kube_read import get
from scaletrain_cli.repositories.filesystem_configuration_repository import FilesystemConfigurationRepository
from scaletrain_cli.gateways.live_train_gateway import scaletrain_api_instance

HERE = Path(__file__).resolve().parent
supervisor = HOST = S3 = None   # set by install()


def pods(job_id):
    return json.loads(get('/api/v1/namespaces/train/pods',
        {'labelSelector': 'scaletrain/job_id='+job_id}, timeout=10))


def api_status(job_id):
    try:
        with scaletrain_api_instance(HOST) as api:
            status = api.get_job(job_id, _request_timeout=(10, 20)).to_dict()['status']
        return {'SUCCEEDED': 'COMPLETED', 'CANCELLED': 'CANCELED',
                'PENDING': 'QUEUED', 'EXPIRED': 'FAILED', 'UNKNOWN': None}.get(status, status)
    except (Exception, SystemExit) as error:
        # The CLI SDK exits on ApiException, including transient 503 responses.
        # A failed status observation must not terminate this recovery monitor.
        print('STATUS_OBSERVATION_ERROR '+type(error).__name__, flush=True)
        return None


def job_status(job_id):
    try:
        if supervisor._classify_pod_payload(pods(job_id)) == 'IN_PROGRESS':
            return 'IN_PROGRESS'
    except Exception as error:
        print('POD_OBSERVATION_ERROR '+type(error).__name__, flush=True)
    # A terminated pod can be a suspended Kueue workload. Require the control
    # plane's status before treating it as terminal and considering a relaunch.
    return api_status(job_id)


def pod_name(job_id):
    try:
        items = pods(job_id)['items']
        active = [p for p in items if p['status']['phase'] in ('Running', 'Pending')]
        names = sorted(p['metadata']['name'] for p in (active or items))
        return names[0] if names else None
    except Exception:
        return None


def capture(*, job_id, attempt, log_dir):
    name = pod_name(job_id)
    if name is None:
        return None
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir/f'attempt-{attempt:03d}-{job_id}-{name}.log'
    stream = path.open('a', encoding='utf-8')
    path.chmod(0o600)
    process = subprocess.Popen(['/usr/bin/python3', str(HERE/'follow_proxy_log.py'), name],
        stdout=stream, stderr=subprocess.STDOUT, text=True)
    return process, stream, name


def install():
    """Load supervise_borrowing_job.py and point its observation hooks at the readers above."""
    global supervisor, HOST, S3
    spec = importlib.util.spec_from_file_location('recovery_supervisor', HERE.parent/'supervise_borrowing_job.py')
    supervisor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(supervisor)
    HOST = FilesystemConfigurationRepository().read().get_train_service_host_url()
    S3 = boto3.client('s3', region_name='us-west-2', config=Config(
        connect_timeout=10, read_timeout=20, retries={'max_attempts': 2}))
    supervisor._job_status = job_status
    supervisor._scale_train_status = api_status
    supervisor._pod_name = pod_name
    supervisor._start_pod_log_capture = capture
    supervisor._read_s3_json_object = lambda uri: supervisor._read_s3_json_object_sdk(S3, uri)


if __name__ == '__main__':
    install()
    os.umask(0o077)
    supervisor.main()
