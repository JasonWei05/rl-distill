"""Capture container logs over the existing private read-only Kubernetes proxy."""
import argparse
import re
import sys
import time
import urllib.parse

from kube_read import Connection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('pod')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z0-9][a-z0-9.-]*', args.pod):
        parser.error('Invalid pod name')
    last_stamp = None
    last_lines = set()
    while True:
        connection = Connection('localhost', timeout=90)
        try:
            query = {'timestamps': 'true', 'follow': str(not args.once).lower()}
            if last_stamp:
                query['sinceTime'] = last_stamp
            connection.request('GET', '/api/v1/namespaces/train/pods/'+args.pod+'/log?'+urllib.parse.urlencode(query))
            response = connection.getresponse()
            if response.status == 404:
                return
            if response.status != 200:
                raise RuntimeError('log HTTP status '+str(response.status))
            while True:
                raw = response.readline()
                if not raw:
                    return  # Container ended; supervisor discovers its replacement.
                line = raw.decode(errors='replace')
                stamp = line.split(' ', 1)[0]
                if re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z', stamp):
                    if stamp == last_stamp and line in last_lines:
                        continue
                    if stamp != last_stamp:
                        last_stamp, last_lines = stamp, set()
                    last_lines.add(line)
                sys.stdout.write(line)
                sys.stdout.flush()
        except Exception as error:
            print('LOG_OBSERVATION_ERROR '+type(error).__name__, flush=True)
            if args.once:
                raise SystemExit(1)
            time.sleep(5)
        finally:
            connection.close()


if __name__ == '__main__':
    main()
