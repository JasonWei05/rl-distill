"""The supervisor entry point of the Qwen3 v2 runs (rl-distill-scripts/scale_train/qwen3_v2/supervise_with_proxy.py) and its
read-only Kubernetes access (kube_read.py, follow_proxy_log.py).

The ScaleTrain SDK is not installed in the test environments, so its two imports are stub modules; boto3 is a fake; the
kubectl proxy is an HTTP server on a UNIX socket in the test's tmp dir. supervise_borrowing_job.py is the tracked one."""
import http.server
import importlib.util
import io
from pathlib import Path
import socketserver
import subprocess
import sys
import threading
import types

import pytest

REPO = Path(__file__).resolve().parents[2]
V2 = REPO / 'rl-distill-scripts/scale_train/qwen3_v2'
HOOKS = ('_job_status', '_scale_train_status', '_pod_name', '_start_pod_log_capture', '_read_s3_json_object')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Api:
    """What scaletrain_api_instance(host) yields: get_job(id).to_dict()['status'] from `statuses`, or the exception stored there."""

    def __init__(self, sdk, host):
        self.sdk, self.host = sdk, host

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_job(self, job_id, _request_timeout):
        self.sdk.calls.append((self.host, job_id, _request_timeout))
        status = self.sdk.statuses[job_id]
        if isinstance(status, BaseException):
            raise status
        return types.SimpleNamespace(to_dict=lambda: {'status': status, 'command': 'not read'})


@pytest.fixture
def sdk(monkeypatch):
    """Stub ScaleTrain SDK modules and a fake boto3; records config reads, S3 clients and status calls."""
    state = types.SimpleNamespace(config_reads=0, clients=[], calls=[], statuses={})

    class Repository:
        def read(self):
            state.config_reads += 1
            return types.SimpleNamespace(get_train_service_host_url=lambda: 'https://train.example')

    def client(service, **kwargs):
        state.clients.append((service, kwargs))
        return types.SimpleNamespace(name='s3 client')

    modules = {name: types.ModuleType(name) for name in (
        'scaletrain_cli', 'scaletrain_cli.repositories', 'scaletrain_cli.repositories.filesystem_configuration_repository',
        'scaletrain_cli.gateways', 'scaletrain_cli.gateways.live_train_gateway', 'boto3')}
    modules['scaletrain_cli.repositories.filesystem_configuration_repository'].FilesystemConfigurationRepository = Repository
    modules['scaletrain_cli.gateways.live_train_gateway'].scaletrain_api_instance = lambda host: Api(state, host)
    modules['boto3'].client = client
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, 'kube_read', load(V2 / 'kube_read.py', 'kube_read'))   # the wrapper's `from kube_read import get`
    return state


@pytest.fixture
def wrapper(sdk):
    return load(V2 / 'supervise_with_proxy.py', 'qwen3_v2_supervise_with_proxy')


def pods(*phases):
    return {'items': [{'metadata': {'name': name}, 'status': {'phase': phase}} for name, phase in phases]}


def test_import_loads_no_supervisor_and_reads_no_configuration(wrapper, sdk):
    assert wrapper.supervisor is None and wrapper.HOST is None and wrapper.S3 is None
    assert sdk.config_reads == 0 and not sdk.clients and not sdk.calls


def test_install_points_the_tracked_supervisors_readers_at_the_sdk_and_the_proxy(wrapper, sdk):
    stock = load(REPO / 'rl-distill-scripts/scale_train/supervise_borrowing_job.py', 'stock_supervisor')
    for name in HOOKS + ('_read_s3_json_object_sdk', '_classify_pod_payload', 'main'):
        assert callable(getattr(stock, name)), name   # every hook replaces a function the supervisor really has

    wrapper.install()
    supervisor = wrapper.supervisor
    assert Path(supervisor.__file__) == REPO / 'rl-distill-scripts/scale_train/supervise_borrowing_job.py'
    assert (supervisor._job_status, supervisor._scale_train_status) == (wrapper.job_status, wrapper.api_status)
    assert (supervisor._pod_name, supervisor._start_pod_log_capture) == (wrapper.pod_name, wrapper.capture)
    assert wrapper.HOST == 'https://train.example' and sdk.config_reads == 1
    (service, kwargs), = sdk.clients
    assert (service, kwargs['region_name']) == ('s3', 'us-west-2')
    assert (kwargs['config'].connect_timeout, kwargs['config'].read_timeout, kwargs['config'].retries) == (10, 20, {'max_attempts': 2})
    seen = []
    supervisor._read_s3_json_object_sdk = lambda client, uri: seen.append((client, uri)) or {'ok': True}
    assert supervisor._read_s3_json_object('s3://bucket/run_complete.json') == {'ok': True}
    assert seen == [(wrapper.S3, 's3://bucket/run_complete.json')]
    assert {name for name in HOOKS if getattr(supervisor, name) is getattr(stock, name)} == set()
    assert supervisor.main.__code__.co_code == stock.main.__code__.co_code   # main itself is the stock one


@pytest.mark.parametrize('sdk_status, expected', [
    ('SUCCEEDED', 'COMPLETED'), ('CANCELLED', 'CANCELED'), ('PENDING', 'QUEUED'), ('EXPIRED', 'FAILED'), ('UNKNOWN', None),
    ('RUNNING', 'RUNNING'), ('FAILED', 'FAILED'), ('QUEUED', 'QUEUED'),
])
def test_api_status_maps_sdk_names_to_the_supervisors(wrapper, sdk, sdk_status, expected):
    wrapper.HOST = 'https://train.example'
    sdk.statuses['job_1'] = sdk_status
    assert wrapper.api_status('job_1') == expected
    assert sdk.calls == [('https://train.example', 'job_1', (10, 20))]


@pytest.mark.parametrize('error', [RuntimeError('503'), SystemExit(1), KeyError('status')])
def test_a_failed_status_read_is_unknown_not_fatal(wrapper, sdk, capsys, error):
    sdk.statuses['job_1'] = error   # the CLI SDK exits the process on an API error
    assert wrapper.api_status('job_1') is None
    assert capsys.readouterr().out == f'STATUS_OBSERVATION_ERROR {type(error).__name__}\n'


def test_job_status_trusts_a_live_pod_and_asks_the_control_plane_otherwise(wrapper, sdk, monkeypatch, capsys):
    wrapper.install()
    payloads = {'job_run': pods(('p-0', 'Running')), 'job_pend': pods(('p-0', 'Pending')), 'job_done': pods(('p-0', 'Succeeded')),
                'job_none': pods(), 'job_fail': pods(('p-0', 'Failed'))}
    asked = []
    monkeypatch.setattr(wrapper, 'pods', lambda job_id: asked.append(job_id) or payloads[job_id])
    sdk.statuses.update(job_done='SUCCEEDED', job_none='PENDING', job_fail='RUNNING', job_err='CANCELLED')
    assert wrapper.job_status('job_run') == 'IN_PROGRESS' and wrapper.job_status('job_pend') == 'IN_PROGRESS'
    assert not sdk.calls                                    # a running or pending pod needs no control-plane read
    assert wrapper.job_status('job_done') == 'COMPLETED'
    assert wrapper.job_status('job_none') == 'QUEUED'
    assert wrapper.job_status('job_fail') == 'RUNNING'      # a failed pod of a suspended workload is not a failed job
    assert capsys.readouterr().out == ''
    assert wrapper.job_status('job_err') == 'CANCELED'      # pod read failed (KeyError in the fake): control plane decides
    assert capsys.readouterr().out == 'POD_OBSERVATION_ERROR KeyError\n'
    assert [job for _, job, _ in sdk.calls] == ['job_done', 'job_none', 'job_fail', 'job_err'] and len(asked) == 6


def test_pod_name_prefers_live_pods_then_the_first_by_name(wrapper, monkeypatch):
    payloads = {'a': pods(('pod-b', 'Failed'), ('pod-z', 'Running'), ('pod-c', 'Pending')), 'b': pods(('pod-b', 'Failed'), ('pod-a', 'Succeeded')),
                'c': pods()}
    monkeypatch.setattr(wrapper, 'pods', lambda job_id: payloads[job_id])
    assert [wrapper.pod_name(job) for job in ('a', 'b', 'c', 'unreadable')] == ['pod-c', 'pod-a', None, None]


def test_pods_asks_the_proxy_for_the_jobs_pods(wrapper, monkeypatch):
    asked = []
    monkeypatch.setattr(wrapper, 'get', lambda path, query, timeout: asked.append((path, query, timeout)) or '{"items": []}')
    assert wrapper.pods('job_1') == {'items': []}
    assert asked == [('/api/v1/namespaces/train/pods', {'labelSelector': 'scaletrain/job_id=job_1'}, 10)]


def test_capture_follows_the_pod_log_through_the_proxy_into_a_private_file(wrapper, monkeypatch, tmp_path):
    started = []

    def popen(argv, stdout, stderr, text):
        started.append((argv, stdout.name, stderr, text))
        return 'process'
    monkeypatch.setattr(wrapper, 'pod_name', lambda job_id: {'job_1': 'pod-a'}.get(job_id))
    monkeypatch.setattr(subprocess, 'Popen', popen)
    assert wrapper.capture(job_id='job_0', attempt=1, log_dir=tmp_path / 'none') is None
    assert not started and not (tmp_path / 'none').exists()
    process, stream, name = wrapper.capture(job_id='job_1', attempt=3, log_dir=tmp_path / 'pod-logs')
    stream.close()
    path = tmp_path / 'pod-logs/attempt-003-job_1-pod-a.log'
    assert (process, name, stream.name) == ('process', 'pod-a', str(path)) and path.stat().st_mode & 0o777 == 0o600
    assert started == [(['/usr/bin/python3', str(V2 / 'follow_proxy_log.py'), 'pod-a'], str(path), subprocess.STDOUT, True)]


# ---- kube_read.py and follow_proxy_log.py against a fake proxy on a UNIX socket

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.paths.append(self.path)
        status, body = self.server.reply
        self.send_response(status)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class Proxy(socketserver.UnixStreamServer):
    def get_request(self):
        request, _ = super().get_request()
        return request, ('proxy', 0)   # the handler formats a (host, port) client address


@pytest.fixture
def proxy(tmp_path, monkeypatch):
    """A fake kubectl proxy; yields (server, kube_read, follow_proxy_log) with RL_DISTILL_KUBE_SOCKET pointing at it."""
    server = Proxy(str(tmp_path / 'api.sock'), Handler)
    server.paths, server.reply = [], (200, b'{"items": []}')
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv('RL_DISTILL_KUBE_SOCKET', str(tmp_path / 'api.sock'))
    kube_read = load(V2 / 'kube_read.py', 'kube_read')
    monkeypatch.setitem(sys.modules, 'kube_read', kube_read)   # follow_proxy_log's `from kube_read import Connection`
    try:
        yield server, kube_read, load(V2 / 'follow_proxy_log.py', 'qwen3_v2_follow_proxy_log')
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_kube_read_gets_only_training_pod_paths(proxy, monkeypatch):
    server, kube_read, _ = proxy
    assert kube_read.SOCKET == server.server_address
    assert kube_read.get('/api/v1/namespaces/train/pods', {'labelSelector': 'scaletrain/job_id=job_1'}) == '{"items": []}'
    assert server.paths == ['/api/v1/namespaces/train/pods?labelSelector=scaletrain%2Fjob_id%3Djob_1']
    for path in ('/api/v1/namespaces/train/secrets', '/api/v1/namespaces/default/pods', '/api/v1/nodes'):
        with pytest.raises(ValueError, match='Only training pod reads'):
            kube_read.get(path)
    assert len(server.paths) == 1                           # refused before any request
    server.reply = (403, b'forbidden')
    with pytest.raises(RuntimeError, match='HTTP 403'):
        kube_read.get('/api/v1/namespaces/train/pods/pod-a/log')
    monkeypatch.delenv('RL_DISTILL_KUBE_SOCKET')
    assert load(V2 / 'kube_read.py', 'kube_read_default').SOCKET == '/tmp/rl-distill-kube-ro-20261104/api.sock'


def run_follower(module, monkeypatch, capsys, *argv):
    monkeypatch.setattr(sys, 'argv', ['follow_proxy_log.py', *argv])
    module.main()
    return capsys.readouterr().out


def test_follow_proxy_log_copies_the_container_log_once(proxy, monkeypatch, capsys):
    server, _, follower = proxy
    log = b'2026-12-03T10:00:00.5Z step:1\n2026-12-03T10:00:01Z step:2\nno timestamp\n'
    server.reply = (200, log)
    assert run_follower(follower, monkeypatch, capsys, 'pod-a', '--once') == log.decode()
    assert server.paths == ['/api/v1/namespaces/train/pods/pod-a/log?timestamps=true&follow=false']
    server.reply = (404, b'')                               # the pod is gone: nothing to copy, no error
    assert run_follower(follower, monkeypatch, capsys, 'pod-a', '--once') == ''
    server.reply = (500, b'')
    with pytest.raises(SystemExit) as exit_info:
        run_follower(follower, monkeypatch, capsys, 'pod-a', '--once')
    assert exit_info.value.code == 1 and capsys.readouterr().out == 'LOG_OBSERVATION_ERROR RuntimeError\n'


@pytest.mark.parametrize('pod', ['Pod-A', 'pod/../secrets', '-pod', 'pod a'])
def test_follow_proxy_log_refuses_a_malformed_pod_name(proxy, monkeypatch, capsys, pod):
    server, _, follower = proxy
    monkeypatch.setattr(sys, 'stderr', io.StringIO())
    with pytest.raises(SystemExit) as exit_info:
        run_follower(follower, monkeypatch, capsys, '--once', '--', pod)
    assert exit_info.value.code == 2 and not server.paths
