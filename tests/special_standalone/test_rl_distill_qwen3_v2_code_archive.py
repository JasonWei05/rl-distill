"""The code-archive builder of the Qwen3 v2 runs (rl-distill-scripts/scale_train/qwen3_v2/build_code_archive.py) on small
tarballs in the test's tmp dir. Nothing is uploaded: the builder has no S3 access.

The last test repeats the builder's one recorded use next to the plan-directory script it was ported from. It needs a copy of
that script and of the r4 RL archive, so it is skipped unless both are named:
  QWEN3_V2_ORIGINALS    directory with qwen3-easymed-lrbatch-a-20261127/stage_code_archive.py
  QWEN3_V2_R4_ARCHIVE   local copy of qwen3-v2-resume-fixed-wandb-sync-4band-515c3d00...tar.gz"""
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tarfile

import pytest

REPO = Path(__file__).resolve().parents[2]
V2 = REPO / 'rl-distill-scripts/scale_train/qwen3_v2'
ORIGINALS = os.environ.get('QWEN3_V2_ORIGINALS')
R4_ARCHIVE = os.environ.get('QWEN3_V2_R4_ARCHIVE')
NAME = 'qwen3-v2-test'
# (name, type, mode, mtime, bytes): the base archive, in this order
BASE = [('pkg', 'dir', 0o775, 1000, None), ('pkg/a.py', 'file', 0o664, 1001, b'a = 1\n'), ('pkg/run.sh', 'file', 0o775, 1002, b'#!/bin/bash\n'),
        ('tests', 'dir', 0o775, 1003, None), ('tests/test_a.py', 'file', 0o644, 1004, b'assert True\n'),
        ('pkg/link.py', 'link', 0o777, 1005, 'a.py')]
OWNER = {'pkg/run.sh': ('worker', 'staff', 501, 20)}   # every other member: ('dev', 'dev', 1000, 1000)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.delenv('QWEN3_V2_S3_ROOT', raising=False)
    monkeypatch.setitem(sys.modules, 'plan_dirs', load(V2 / 'plan_dirs.py', 'plan_dirs'))
    return load(V2 / 'build_code_archive.py', 'qwen3_v2_build_code_archive')


def write_base(path, members=BASE):
    with tarfile.open(path, 'w:gz') as t:
        for name, kind, mode, mtime, body in members:
            info = tarfile.TarInfo(name)
            info.mode, info.mtime = mode, mtime
            info.uname, info.gname, info.uid, info.gid = OWNER.get(name, ('dev', 'dev', 1000, 1000))
            if kind == 'dir':
                info.type = tarfile.DIRTYPE
            elif kind == 'link':
                info.type, info.linkname = tarfile.SYMTYPE, body
            else:
                info.size = len(body)
            t.addfile(info, io.BytesIO(body) if kind == 'file' else None)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tree(root, files):
    for rel, body in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(body)
    return root


def members(path):
    """{name: (type, mode, mtime, owner, bytes or link target)} in archive order."""
    out = {}
    with tarfile.open(path, 'r:gz') as t:
        for m in t.getmembers():
            body = t.extractfile(m).read() if m.isfile() else m.linkname if m.issym() else None
            out[m.name] = (m.type, m.mode, m.mtime, (m.uname, m.gname, m.uid, m.gid), body)
    return out


def build(builder, tmp_path, *, changed=(), new=(), tree=None, base=BASE, out='out', sha=None):
    base_path = tmp_path / 'base.tar.gz'
    digest = write_base(base_path, base)
    argv = [str(base_path), str(tree or tmp_path / 'tree'), str(tmp_path / out), '--name', NAME, '--base-sha256', sha or digest]
    return builder.main(argv + (['--changed', *changed] if changed else []) + (['--new', *new] if new else []))


def test_the_archive_is_the_base_with_changed_bytes_and_appended_new_members(builder, tmp_path, capsys):
    write_tree(tmp_path / 'tree', {'pkg/run.sh': b'#!/bin/bash\necho changed\n', 'pkg/a.py': b'a = 2\n', 'pkg/new.py': b'new = 1\n',
                                   'tests/test_new.py': b'assert 1\n', 'pkg/not_listed.py': b'stays out\n'})
    rec = build(builder, tmp_path, changed=['pkg/run.sh', 'pkg/a.py'], new=['pkg/new.py', 'tests/test_new.py'])
    path = Path(rec['local_path'])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert path == tmp_path / 'out' / f'{NAME}-{digest}.tar.gz'             # the name carries the sha256 of the file itself
    base, built = members(tmp_path / 'base.tar.gz'), members(path)
    assert list(built) == [m[0] for m in BASE] + ['pkg/new.py', 'tests/test_new.py']
    for name in ('pkg', 'tests', 'tests/test_a.py', 'pkg/link.py'):
        assert built[name] == base[name]                                    # untouched members: type, mode, mtime, owner, bytes
    assert built['pkg/a.py'] == base['pkg/a.py'][:4] + (b'a = 2\n',)       # changed members keep mode, mtime and owner
    assert built['pkg/run.sh'] == (tarfile.REGTYPE, 0o775, 1002, ('worker', 'staff', 501, 20), b'#!/bin/bash\necho changed\n')
    for name, body in (('pkg/new.py', b'new = 1\n'), ('tests/test_new.py', b'assert 1\n')):
        assert built[name] == (tarfile.REGTYPE, 0o664, 1002, ('worker', 'staff', 501, 20), body)   # owner / mtime of the first --changed
    assert rec == {'local_path': str(path), 'sha256': digest, 's3_uri': f's3://scale-ml/genai/rl-distill/code/{path.name}',
                   'base_sha256': hashlib.sha256((tmp_path / 'base.tar.gz').read_bytes()).hexdigest(), 'entries': 8, 'base_entries': 6,
                   'changed': ['pkg/run.sh', 'pkg/a.py'], 'new': ['pkg/new.py', 'tests/test_new.py'], 'uploaded': False}
    assert json.loads((tmp_path / 'out/code_archive.json').read_text()) == rec == json.loads(capsys.readouterr().out)
    assert sorted(p.name for p in (tmp_path / 'out').iterdir()) == ['code_archive.json', path.name]


def test_the_same_inputs_give_the_same_archive_name(builder, tmp_path):
    write_tree(tmp_path / 'tree', {'pkg/a.py': b'a = 2\n', 'pkg/new.py': b'new = 1\n'})
    first = build(builder, tmp_path, changed=['pkg/a.py'], new=['pkg/new.py'], out='one')
    second = build(builder, tmp_path, changed=['pkg/a.py'], new=['pkg/new.py'], out='two')
    assert first['sha256'] == second['sha256'] and Path(first['local_path']).read_bytes() == Path(second['local_path']).read_bytes()
    assert Path(first['local_path']).read_bytes()[4:8] == b'\0\0\0\0'      # gzip header mtime 0
    write_tree(tmp_path / 'tree', {'pkg/a.py': b'a = 3\n'})
    assert build(builder, tmp_path, changed=['pkg/a.py'], new=['pkg/new.py'], out='three')['sha256'] != first['sha256']


def test_without_changed_members_new_ones_take_the_first_files_owner_and_time(builder, tmp_path):
    write_tree(tmp_path / 'tree', {'tests/test_new.py': b'assert 1\n'})
    rec = build(builder, tmp_path, new=['tests/test_new.py'])
    built = members(rec['local_path'])
    assert built['tests/test_new.py'] == (tarfile.REGTYPE, 0o664, 1001, ('dev', 'dev', 1000, 1000), b'assert 1\n')   # pkg/a.py's
    assert rec['changed'] == [] and rec['entries'] == 7


def test_no_changes_copy_the_base_members(builder, tmp_path):
    rec = build(builder, tmp_path)
    assert members(rec['local_path']) == members(tmp_path / 'base.tar.gz') and rec['entries'] == rec['base_entries'] == 6


def test_the_s3_uri_follows_the_s3_root(monkeypatch, tmp_path):
    monkeypatch.setenv('QWEN3_V2_S3_ROOT', 's3://bucket/root')
    monkeypatch.setitem(sys.modules, 'plan_dirs', load(V2 / 'plan_dirs.py', 'plan_dirs'))
    rec = build(load(V2 / 'build_code_archive.py', 'qwen3_v2_build_code_archive'), tmp_path)
    assert rec['s3_uri'] == f"s3://bucket/root/code/{NAME}-{rec['sha256']}.tar.gz"


@pytest.mark.parametrize('case', ['base sha256', 'changed not in base', 'changed is a directory', 'new already in base', 'new without its directory',
                                  'new at top level', 'top-level ./', './ prefix', 'absolute member', 'parent reference'])
def test_refusals_write_nothing(builder, tmp_path, case):
    tree = write_tree(tmp_path / 'tree', {'pkg/a.py': b'a = 2\n', 'pkg/b.py': b'b = 1\n', 'other/c.py': b'c = 1\n', 'top.py': b't = 1\n'})
    (tree / 'tests').mkdir()
    kwargs = {'base sha256': dict(sha='0' * 64), 'changed not in base': dict(changed=['pkg/b.py']), 'changed is a directory': dict(changed=['tests']),
              'new already in base': dict(new=['pkg/a.py']), 'new without its directory': dict(new=['other/c.py']), 'new at top level': dict(new=['top.py']),
              'top-level ./': dict(base=[('.', 'dir', 0o775, 999, None)] + BASE),
              './ prefix': dict(base=BASE + [('./pkg/x.py', 'file', 0o664, 1, b'')]),
              'absolute member': dict(base=BASE + [('/etc/x', 'file', 0o664, 1, b'')]),
              'parent reference': dict(base=BASE + [('pkg/../x.py', 'file', 0o664, 1, b'')])}[case]
    with pytest.raises((AssertionError, IsADirectoryError)):
        build(builder, tmp_path, **kwargs)
    assert not (tmp_path / 'out').exists()


def test_importing_the_builder_does_nothing(builder, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    load(V2 / 'build_code_archive.py', 'qwen3_v2_build_code_archive_again')
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(not (ORIGINALS and R4_ARCHIVE), reason='set QWEN3_V2_ORIGINALS and QWEN3_V2_R4_ARCHIVE to compare with the plan-directory script')
def test_the_builder_gives_the_archive_the_plan_directory_script_gave(builder, tmp_path, monkeypatch, capsys):
    """stage_code_archive.py had the base sha256, the changed / new lists and the archive name as constants and filled a dataset
    revision into one changed file; the builder takes them as arguments and substitutes nothing."""
    original = load(Path(ORIGINALS) / 'qwen3-easymed-lrbatch-a-20261127/stage_code_archive.py', 'stage_code_archive')
    monkeypatch.setattr(original, 'HERE', tmp_path / 'record')              # it writes its record next to itself
    (tmp_path / 'record').mkdir()
    revision = 'ab' * 20
    with tarfile.open(R4_ARCHIVE, 'r:gz') as t:
        files = {p: t.extractfile(p).read() + b'# changed\n' for p in original.CHANGED}
    files[original.PREP] += f'REVISION = {original.PLACEHOLDER}\n'.encode()
    files |= {p: f'# new file {p}\n'.encode() for p in original.NEW}
    filled = dict(files) | {original.PREP: files[original.PREP].replace(
        original.PLACEHOLDER.encode(), f'"{revision}"   # Hub commit of the easymed dataset'.encode())}
    changed = [original.PREP] + [p for p in original.CHANGED if p != original.PREP]   # the script takes owner / mtime of new files from PREP
    name = 'qwen3-v2-resume-fixed-wandb-sync-4band-easymed-valsteps'
    for label, flags, tree in (('placeholder', [], files), ('revision', ['--easymed-revision', revision], filled)):
        write_tree(tmp_path / label / 'staged', files)
        monkeypatch.setattr(sys, 'argv', ['stage_code_archive.py', R4_ARCHIVE, str(tmp_path / label / 'staged'), str(tmp_path / label / 'original'), *flags])
        capsys.readouterr()
        original.main()
        theirs = json.loads(capsys.readouterr().out)
        write_tree(tmp_path / label / 'tree', tree)
        ours = builder.main([R4_ARCHIVE, str(tmp_path / label / 'tree'), str(tmp_path / label / 'port'), '--name', name,
                             '--base-sha256', original.BASE_SHA, '--changed', *changed, '--new', *original.NEW])
        assert Path(ours['local_path']).name == Path(theirs['local_path']).name
        assert Path(ours['local_path']).read_bytes() == Path(theirs['local_path']).read_bytes()
        same = ('sha256', 's3_uri', 'entries', 'base_entries', 'new', 'uploaded')
        assert {k: ours[k] for k in same} == {k: theirs[k] for k in same}
        assert sorted(ours['changed']) == sorted(theirs['changed']) and theirs['base_s3_uri'].endswith(f"-{ours['base_sha256']}.tar.gz")
