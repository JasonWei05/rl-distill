"""rl-distill-scripts/paper/extract_snapshots.py: cutting the paper's data snapshots out of result pages."""
import importlib.util
import json
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "rl-distill-scripts/paper/extract_snapshots.py"
spec = importlib.util.spec_from_file_location("paper_extract_snapshots", SOURCE)
snap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(snap)

RUN = {"lr": "4e-05", "status": "done", "seeds": 2, "train": {"score": [[128, 39.0]]},
       "val": [[0, 38.1, 0.0, 0.0], [8192, 44.0, 2929.7, 2929.7, 0, 0.38]]}
SIZE = {"updated": "2026-12-03 04:59 UTC", "lrs": ["4e-05", "8e-05"], "model": "20M-5B", "grid": "<p>text</p>",
        "batches": [{"prompts": 2, "rollouts": 32, "runs": [RUN, None]}], "laws": {"points": []}}
SLIM = {"model": "20M-5B", "updated": "2026-12-03 04:59 UTC", "lrs": ["4e-05", "8e-05"],
        "batches": [{"rollouts": 32, "runs": [{"lr": "4e-05", "seeds": 2,
                                               "val": [[0, 38.1, 0.0], [8192, 44.0, 2929.7]]}, None]}]}


def page(d):
    return f"<html><script>\nconst D = {json.dumps(d, separators=(',', ':'))};\nrender(D);</script></html>"


def write(tmp_path, name, text):
    (tmp_path / name).write_text(text, encoding="utf-8")
    return str(tmp_path / name)


def test_embedded_decodes_the_value_after_the_marker():
    html = 'const P=[{"title":"0.6B"}];const P=[{"title":"1.7B student","note":"a<\\/b> ·"}];const P0=[1];x'
    assert snap.embedded(html, "const P=") == [{"title": "0.6B"}]
    assert snap.embedded(html, "const P=", '[{"title":"1.7B student') == [{"title": "1.7B student", "note": "a</b> ·"}]
    assert snap.embedded(html, "const P0=") == [1]
    with pytest.raises(ValueError):
        snap.embedded(html, "const CURVES=")


def test_slim_scaling_keeps_what_the_scaling_scripts_read():
    assert snap.slim_scaling(SIZE) == SLIM
    assert snap.slim_scaling(SLIM) == SLIM


def test_cli_writes_each_snapshot(tmp_path, capsys):
    out = tmp_path / "out"
    band = lambda built, done: {"built": built, "planned": 2, "rl": {"20m": [[1.0, 10.0]]},
                                "runs": [{"name": "a", "done": True}, {"name": "b", "done": done}]}
    bands = {"B1": band("2026-12-03 17:42 UTC", True), "B2": band("2026-12-02 17:38 UTC", True),
             "B3": band("2026-12-03 17:39 UTC", False)}
    snap.main(["--out", str(out), "chess", *(write(tmp_path, f"{b}.html", page(d)) for b, d in bands.items())])
    assert json.loads((out / "chess_opd_pages.json").read_text()) == bands
    assert "built 2026-12-03 17:39 UTC, 1 of 2 runs done, 2 planned" in capsys.readouterr().out

    snap.main(["--out", str(out), "matched", write(tmp_path, "m.html", page(bands["B3"]))])
    assert json.loads((out / "chess_matched_b3.json").read_text()) == bands["B3"]

    consts = {"P": [{"title": "1.7B student · Easy"}], "P0": [{"title": "0.6B student"}], "CURVES": {"r": [[0, 0.1]]},
              "CURVESF": {"r": [[10, 1e17, 0.1]]}}
    board = '<p>updated 2026-12-03 18:51 UTC</p><script>const P=[{"title":"0.6B"}];' + "".join(
        f"const {k}={json.dumps(v, separators=(',', ':'))};" for k, v in consts.items()) + "</script>"
    snap.main(["--out", str(out), "math", write(tmp_path, "board.html", board)])
    names = {"P": "math_rule_pareto", "P0": "math_top5", "CURVES": "math_curves_steps", "CURVESF": "math_curvesf"}
    assert {k: json.loads((out / f"{names[k]}.json").read_text()) for k in consts} == consts
    assert "board updated 2026-12-03 18:51 UTC" in capsys.readouterr().out

    rls = '<script type="application/json" id="data">' + json.dumps(
        {"updated": "2026-12-03 04:54 UTC", "sizes": [dict(SIZE, model="20M"), SIZE]}) + "</script>"
    snap.main(["--out", str(out), "scaling", write(tmp_path, "rls.html", rls)])
    assert json.loads((out / "20m5b.json").read_text()) == SLIM

    with pytest.raises(SystemExit):
        snap.main(["--out", str(out), "chess", str(tmp_path / "B1.html")])


def test_committed_snapshots():
    data = sorted(snap.DATA.iterdir())
    assert [p.name for p in data] == ["20m5b.json", "chess_matched_b3.json", "chess_opd_pages.json",
                                      "math_curves_steps.json", "math_curvesf.json", "math_rule_pareto.json",
                                      "math_top5.json"]
    assert all(p.stat().st_size < 500_000 for p in data)
    scaling = json.loads((snap.DATA / "20m5b.json").read_text())
    assert snap.slim_scaling(scaling) == scaling
