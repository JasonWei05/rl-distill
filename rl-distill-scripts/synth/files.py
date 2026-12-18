"""Run-dir file helpers. Files are written whole: to <path>.tmp, then renamed, so a reader (or the S3 mirror, which skips
*.tmp*) never sees a partial file."""

import json
import os


def atomic(path, write):
    """write(tmp_path), then move it to path."""
    write(path + ".tmp")
    os.replace(path + ".tmp", path)


def write_json(path, obj):
    def write(tmp):
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=1)
    atomic(path, write)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def append_jsonl(path, row):
    """Append a row to a JSON-lines file (numbers that are not JSON's, a tensor or a numpy scalar, as floats)."""
    with open(path, "a") as f:
        f.write(json.dumps(row, default=float) + "\n")


def trim_jsonl(path, keep):
    """Rewrite a JSON-lines file, if there is one, with the rows keep(row) holds for. A last line cut short (the process
    ended inside its write) is dropped."""
    if not os.path.exists(path):
        return

    def kept(line):
        try:
            return keep(json.loads(line))
        except json.JSONDecodeError:
            return False

    with open(path) as f:
        lines = [line.rstrip("\n") + "\n" for line in f if kept(line)]  # a last row without its newline gets one

    def write(tmp):
        with open(tmp, "w") as f:
            f.writelines(lines)
    atomic(path, write)
