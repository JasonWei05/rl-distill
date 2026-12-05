"""Read-only pod / pod-log access through a private, same-identity `kubectl proxy` on a UNIX socket.

The proxy must already be running (README.md, "Restart after a devbox reboot"). It accepts only GETs of training pods and their
logs. Socket path: $RL_DISTILL_KUBE_SOCKET, default /tmp/rl-distill-kube-ro-20261104/api.sock.
Usage (probe): kube_read.py JOB_ID"""
import http.client
import json
import os
import socket
import urllib.parse

SOCKET = os.environ.get('RL_DISTILL_KUBE_SOCKET') or '/tmp/rl-distill-kube-ro-20261104/api.sock'


class Connection(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(SOCKET)


def get(path, query=None, timeout=35):
    if not path.startswith('/api/v1/namespaces/train/pods'):
        raise ValueError('Only training pod reads are supported')
    connection = Connection('localhost', timeout=timeout)
    try:
        connection.request('GET', path + ('?' + urllib.parse.urlencode(query) if query else ''))
        response = connection.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f'Kubernetes read returned HTTP {response.status}')
        return data.decode()
    finally:
        connection.close()


if __name__ == '__main__':
    import sys
    import time
    start = time.monotonic()
    data = json.loads(get('/api/v1/namespaces/train/pods', {'labelSelector': 'scaletrain/job_id=' + sys.argv[1]}))
    print(json.dumps({'elapsed_s': time.monotonic()-start, 'pods': [
        {'name': p['metadata']['name'], 'uid': p['metadata']['uid'], 'phase': p['status']['phase']}
        for p in data['items']]}))
