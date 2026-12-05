"""Build a content-addressed code archive for ScaleTrain pods from an existing archive plus changed / new files. Never uploads.

Pods of the Qwen3 v2 runs execute `launch_st_job.py --code-s3-uri <S3 root>/code/<name>-<sha256>.tar.gz`, not a git ref; a new
archive is the previous one with a few files replaced. Members of BASE_TGZ are copied in their original order with their modes,
owners and mtimes; --changed members get TREE's bytes; --new members are appended with mode 0664 and the owner / mtime of the
first changed member (of the first regular file when nothing changes). The archive must not have a top-level './' entry: the
pod's `tar --recursive-unlink` then deletes the project root. The file name carries the sha256 of the gzip bytes (gzip mtime 0),
so the same inputs give the same name.

Writes OUT_DIR/<name>-<sha256>.tar.gz and OUT_DIR/code_archive.json (sha256, s3_uri to upload to, base sha256, changed / new).
Use an OUT_DIR on local disk, not EFS. Upload by hand and read the object back to check its sha256.
Usage: build_code_archive.py BASE_TGZ TREE OUT_DIR --name NAME --base-sha256 SHA [--changed PATH ...] [--new PATH ...]"""
import argparse, gzip, hashlib, io, json, tarfile
from pathlib import Path

import plan_dirs as P


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('base'); ap.add_argument('tree'); ap.add_argument('out_dir')
    ap.add_argument('--name', required=True, help='archive name without the hash, e.g. qwen3-v2-resume-fixed-wandb-sync-4band-8b-wrapembed')
    ap.add_argument('--base-sha256', required=True)
    ap.add_argument('--changed', nargs='*', default=[], help='repo-relative paths that exist in BASE_TGZ and are replaced from TREE')
    ap.add_argument('--new', nargs='*', default=[], help='repo-relative paths that are not in BASE_TGZ and are appended from TREE')
    a = ap.parse_args(argv)
    assert sha256(a.base) == a.base_sha256, 'base archive does not have the expected sha256'
    tree, out = Path(a.tree), Path(a.out_dir)
    data = {p: (tree / p).read_bytes() for p in a.changed + a.new}
    buf = io.BytesIO()
    seen = set()
    with tarfile.open(a.base, 'r:gz') as src, tarfile.open(fileobj=buf, mode='w', format=src.format) as dst:
        for m in src.getmembers():
            assert m.name not in ('.', './') and not m.name.startswith(('./', '/')) and '..' not in m.name.split('/'), m.name
            seen.add(m.name)
            if m.name in data:
                assert m.isfile(), m.name
                m.size = len(data[m.name]); dst.addfile(m, io.BytesIO(data[m.name]))
            else:
                dst.addfile(m, src.extractfile(m) if m.isfile() else None)
        assert set(a.changed) <= seen and not set(a.new) & seen
        for p in a.new:
            ref = src.getmember(a.changed[0]) if a.changed else next(m for m in src.getmembers() if m.isfile())
            info = tarfile.TarInfo(p); info.size = len(data[p]); info.mode = 0o664; info.mtime = ref.mtime
            info.uname, info.gname, info.uid, info.gid = ref.uname, ref.gname, ref.uid, ref.gid
            assert str(Path(p).parent) in seen, p
            dst.addfile(info, io.BytesIO(data[p]))
    raw = buf.getvalue()
    gz = io.BytesIO()
    with gzip.GzipFile(fileobj=gz, mode='wb', mtime=0) as f:
        f.write(raw)
    digest = hashlib.sha256(gz.getvalue()).hexdigest()
    path = out / f'{a.name}-{digest}.tar.gz'
    out.mkdir(parents=True, exist_ok=True); path.write_bytes(gz.getvalue())
    with tarfile.open(path, 'r:gz') as t:
        names = t.getnames()
    assert not any(n in ('.', './') or n.startswith('./') for n in names)
    with tarfile.open(a.base, 'r:gz') as t:
        base_names = t.getnames()
    assert names == base_names + a.new
    rec = {'local_path': str(path), 'sha256': digest, 's3_uri': f'{P.S3}/code/{path.name}', 'base_sha256': a.base_sha256,
           'entries': len(names), 'base_entries': len(base_names), 'changed': a.changed, 'new': a.new, 'uploaded': False}
    (out / 'code_archive.json').write_text(json.dumps(rec, indent=2) + '\n')
    print(json.dumps(rec, indent=2))
    return rec


if __name__ == '__main__':
    main()
