"""bench/: the timing scripts measure on a GPU and are run by hand. Here, on any machine: each script's imports and
argument parser (--help), and that the names it takes from the synth modules are still there."""

import ast
import importlib
import inspect
import os
import runpy
import sys

import pytest

SYNTH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(SYNTH, "bench")
SCRIPTS = sorted(n for n in os.listdir(BENCH) if n.endswith(".py"))


@pytest.mark.parametrize("script", SCRIPTS)
def test_help(script, monkeypatch, capsys):
    """--help: the imports resolve and the parser builds; the script exits before it touches a GPU."""
    monkeypatch.setattr(sys, "argv", [script, "--help"])
    monkeypatch.setattr(sys, "path", list(sys.path))  # the script puts synth/ first
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(os.path.join(BENCH, script), run_name="__main__")
    assert stop.value.code == 0 and capsys.readouterr().out.startswith("usage: ")


@pytest.mark.parametrize("script", SCRIPTS)
def test_names_of_the_synth_modules_exist(script):
    """What a script imports from a synth module (model, attn, ops, fastrl, pretrain ...) and every attribute it reads
    from one of those imports (model.GROW, fastrl.Trainer, attn.read) is defined there."""
    with open(os.path.join(BENCH, script)) as f:
        tree = ast.parse(f.read())
    ours = lambda module: os.path.exists(os.path.join(SYNTH, f"{module}.py"))
    names = {}  # the script's name -> the module, class or function it imported
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update({a.asname or a.name: importlib.import_module(a.name) for a in node.names if ours(a.name)})
        elif isinstance(node, ast.ImportFrom) and ours(node.module):
            module = importlib.import_module(node.module)
            missing = [a.name for a in node.names if not hasattr(module, a.name)]
            assert not missing, f"{script}: {node.module} has no {missing}"
            names.update({a.asname or a.name: getattr(module, a.name) for a in node.names})
    assert names, f"{script} uses no synth module"
    missing = sorted({f"{node.value.id}.{node.attr}" for node in ast.walk(tree)
                      if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in names
                      and not hasattr(names[node.value.id], node.attr)})
    assert not missing, f"{script}: {missing} not defined"


def test_sampler_bench_times_the_decoders_parts(monkeypatch):
    """bench_sampler.py wraps the sampler's parts by name (a part model.Decoder no longer has would go untimed without
    an error) and overrides _replay with the decoder's own arguments."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    ns = runpy.run_path(os.path.join(BENCH, "bench_sampler.py"))  # not as __main__: defines, measures nothing
    timed, decoder = ns["Timed"], ns["Decoder"]
    assert {"_compact", "_grow", "_split", "_to", "_capture", "_replay"} <= set(vars(timed)) and issubclass(timed, decoder)
    assert inspect.signature(timed._replay) == inspect.signature(decoder._replay)
