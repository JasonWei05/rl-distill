"""reports/curves.py on hand-made run dirs: best.json records across restarts, run-dir naming, smoothing, compute
frontiers, the S3 mirror command and page templates. No S3, no W&B."""

import json
import os
import types

import pytest

from reports import curves, rls_report
from plans import rl_scale_plan as P


def fake_run(root, name, history, tflops=None, complete=None, **more):
    """A run dir root/name: best.json ({"history": [[step, pass@1]], "tflops": [[step, TFLOPs]], **more}; TFLOPs 10 x the
    step unless given) and, with complete, COMPLETE.json ({"reason": complete})."""
    d = os.path.join(str(root), name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "best.json"), "w") as f:
        json.dump({"history": history, "tflops": [[s, 10.0 * s] for s, _ in history] if tflops is None else tflops, **more}, f)
    if complete:
        with open(os.path.join(d, "COMPLETE.json"), "w") as f:
            json.dump({"reason": complete}, f)
    return d


class NoWandb:
    """A W&B API with no runs."""

    def run(self, path):
        raise ValueError(path)


PREV = {"history": [[0, 0.2], [8, 0.3], [16, 0.4], [24, 0.45]], "tflops": [[0, 0.0], [8, 80.0], [16, 160.0], [24, 240.0]],
        "skip_from_step": 4}


def test_merged_resume_overlap():
    """A restarted record (another --val-n) starts at the resume step: the old record's validations from that step on
    are dropped, the restart step's own validation is the new one."""
    new = {"history": [[16, 0.5], [32, 0.6]], "tflops": [[16, 170.0], [32, 330.0]], "skip_from_step": 16, "best_value": 0.6,
           "previous": PREV}
    m = curves.merged(new)
    assert m["history"] == [[0, 0.2], [8, 0.3], [16, 0.5], [32, 0.6]]
    assert m["tflops"] == [[0, 0.0], [8, 80.0], [16, 170.0], [32, 330.0]]
    assert m["skip_from_step"] == 4 and m["best_value"] == 0.6  # the zero-advantage switch is the first record's
    again = curves.merged({"history": [[32, 0.7], [40, 0.8]], "previous": new})  # a second restart, without tflops
    assert again["history"] == [[0, 0.2], [8, 0.3], [16, 0.5], [32, 0.7], [40, 0.8]]
    assert again["tflops"] == [[0, 0.0], [8, 80.0], [16, 170.0]] and again["skip_from_step"] == 4
    assert curves.merged(PREV) is PREV and curves.merged(None) is None
    assert curves.merged({"history": [], "previous": PREV})["history"] == PREV["history"]  # restarted, not yet validated
    assert "skip_from_step" not in curves.merged({"history": [[8, 0.1]], "previous": {"history": [[0, 0.0]]}})


def test_run_dir_readers(tmp_path):
    fake_run(tmp_path, "a_lv", [[16, 0.5], [32, 0.6]], previous=PREV)
    fake_run(tmp_path, "b_lv", [[0, 0.1]], complete="max_steps")
    assert [h[0] for h in curves.best(tmp_path, "a_lv")["history"]] == [0, 8, 16, 32]
    assert curves.best(tmp_path, "missing") is None
    assert not curves.done(tmp_path, "a_lv") and curves.done(tmp_path, "b_lv") and not curves.done(tmp_path, "missing")


def test_smoothed_and_octave():
    assert curves.smoothed([[0, 0.1], [4, 0.2], [8, 0.6], [12, 0.4]]) == pytest.approx([(0, 15.0), (4, 30.0), (8, 40.0), (12, 50.0)])
    assert curves.smoothed([[0, 0.5]]) == [(0, 50.0)]
    # three budgets in the doubling [16k, 32k), one in the next, two in the one after: every doubling weighs 1 in all
    assert list(curves.octave([16384, 20480, 28672, 32768, 65536, 98304])) == pytest.approx([1 / 3, 1 / 3, 1 / 3, 1, 1 / 2, 1 / 2])


def ladder(root):
    """Two 50m B2 runs (32 and 64 rollouts per update; smoothed scores 15 20 30 35 and 25 30 40 40) and directories a
    frontier must not count."""
    fake_run(root, "50m_5B_B2_b2x4_n16_lr5.66e-05_lv", [[0, 0.1], [64, 0.2], [128, 0.3], [256, 0.4]],
             [[0, 0.0], [64, 1e4], [128, 2e4], [256, 4e4]])
    fake_run(root, "50m_5B_B2_b4x4_n16_lr8e-05_lv", [[0, 0.1], [2, 0.4], [32, 0.4], [64, 0.4]], [[0, 0.0], [2, 1.5e4], [32, 3e4], [64, 6e4]])
    for other in ("50m_5B_B2_b4x4_n16_lr8e-05_lv_early", "50m_5B_B2_b4x4_n16_lr8e-05_s0_ev", "100m_5B_B2_b4x4_n16_lr8e-05_lv",
                  "50m_fkl_B2_b4x4_n16_lr8e-05_lv"):
        fake_run(root, other, [[0, 0.9], [64, 0.9], [128, 0.9]])
    os.makedirs(os.path.join(str(root), "50m_5B_B2_b8x4_n16_lr8e-05_lv"))  # queued: no best.json yet


def test_frontier(tmp_path):
    ladder(tmp_path)
    front, grid, start = curves.frontier(str(tmp_path), "50m_5B_B2")
    assert front == [[1e4, 20.0, 32, 5.66e-05], [1.5e4, 30.0, 64, 8e-05], [3e4, 40.0, 64, 8e-05]]
    # a quarter-doubling of TFLOPs is listed when a validation falls in it, with the best score at or below it: the
    # 32-rollout run's last validation (35 at 4e4 TFLOPs) does not pull the grid down
    assert grid == [[11313.7, 20.0], [16000.0, 30.0], [22627.4, 30.0], [32000.0, 40.0], [45254.8, 40.0], [64000.0, 40.0]]
    assert start == 2e4  # 16,384 rollouts: step 128 of the first run (2e4 TFLOPs), step 64 of the second (6e4)
    # from_step 4 (16 updates): the second run's validation at step 2 does not count
    front, grid, _ = curves.frontier(str(tmp_path), "50m_5B_B2", from_step=4)
    assert front == [[1e4, 20.0, 32, 5.66e-05], [2e4, 30.0, 32, 5.66e-05], [3e4, 40.0, 64, 8e-05]]
    assert grid == [[11313.7, 20.0], [22627.4, 30.0], [32000.0, 40.0], [45254.8, 40.0], [64000.0, 40.0]]
    assert curves.frontier(str(tmp_path), "50m_5B_B2", rates={"5.66e-05"})[0] == [
        [1e4, 20.0, 32, 5.66e-05], [2e4, 30.0, 32, 5.66e-05], [4e4, 35.0, 32, 5.66e-05]]
    assert curves.frontier(str(tmp_path), "200m_5B_B2") == ([], [], 0)
    # top: only the batches of at most that many rollouts per update (the 64-rollout run is left out)
    assert curves.frontier(str(tmp_path), "50m_5B_B2", top=32)[0] == [[1e4, 20.0, 32, 5.66e-05], [2e4, 30.0, 32, 5.66e-05], [4e4, 35.0, 32, 5.66e-05]]
    assert curves.frontier(str(tmp_path), "50m_5B_B2", top=64)[0] == curves.frontier(str(tmp_path), "50m_5B_B2")[0]


def test_frontier_counts_wu10_runs(tmp_path):
    """The 20m-5B grid's runs are named _wu10 (10-update warmup), the ladders' _lv (log validations)."""
    fake_run(tmp_path, "20m_5B_noinj_b2x4_n16_lr8e-05_wu10", [[0, 0.1], [64, 0.3]], [[0, 0.0], [64, 5e3]])
    fake_run(tmp_path, "20m_5B_noinj_b2x4_n16_lr8e-05", [[0, 0.1], [64, 0.9]], [[0, 0.0], [64, 5e3]])  # the 20-step-warmup original
    assert curves.frontier(str(tmp_path), "20m_5B_noinj")[0] == [[5e3, 20.0, 32, 8e-05]]


def test_distilled_and_teacher_cell(tmp_path):
    fake_run(tmp_path, "opd_x", [[0, 0.1], [250, 0.2], [500, 0.6]], [[0, 0.0], [250, 123.44]], complete="max_steps")
    d = curves.distilled(str(tmp_path), "opd_x")
    assert d == {"curve": [[0, 0.0, 15.0], [250, 123.4, 30.0], [500, 0.0, 40.0]], "done": True, "s250": 30.0}
    fake_run(tmp_path, "opd_y", [[0, 0.1], [25, 0.2]])
    assert curves.distilled(str(tmp_path), "opd_y")["s250"] is None and not curves.distilled(str(tmp_path), "opd_y")["done"]
    assert curves.teacher_cell("100m_5B_noinj_b2x4_n16_lr8e-05_lv") == "b2x4_lr8e-05"
    assert curves.teacher_cell("200m_rnd_B1_b1x4_n4_lr4e-05_lv") == "b1x4n4_lr4e-05"  # a group of 4 samples is named
    assert curves.teacher_cell("50m_fkl_B3_b32x4_n16_lr5.66e-05_lv") == "b32x4_lr5.66e-05" and curves.teacher_cell("BASE") == "base"


def test_mirror_command(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(curves.subprocess, "run", lambda cmd, **k: calls.append(cmd) or types.SimpleNamespace(returncode=len(calls) - 1))
    root = curves.mirror(str(tmp_path), "chess_rlb_b3full", "rls", ["*_fkl_B3_*", "*_5B_B3_*"])
    assert root == os.path.join(str(tmp_path), "chess_rlb_b3full", "rls")
    assert calls == [["aws", "s3", "sync", "--only-show-errors", f"{curves.S3}/runs/chess_rlb_b3full/rls", root,
                      "--exclude", "*", "--include", "*_fkl_B3_*/best.json", "--include", "*_fkl_B3_*/COMPLETE.json",
                      "--include", "*_5B_B3_*/best.json", "--include", "*_5B_B3_*/COMPLETE.json"]]
    assert capsys.readouterr().out == ""
    curves.mirror(str(tmp_path), "chess_rlb_b3full", "opd", ["*"])  # the stub's second call fails: the page still builds
    assert "sync of runs/chess_rlb_b3full/opd failed" in capsys.readouterr().out
    monkeypatch.setattr(curves.subprocess, "run", lambda *a, **k: pytest.fail("sync=False must not start a process"))
    assert curves.mirror(str(tmp_path), "chess_rlb_b3full", "opd", ["*"], sync=False).endswith("chess_rlb_b3full/opd")


def test_write_page(tmp_path):
    template = tmp_path / "t.html"
    template.write_text("<h1>__TITLE__</h1>\n%% if a\nonly a\n%% if b c\nb or c: __TITLE__\n%% end\nshared\n%% if c\nonly c\n%% end\n"
                        "<script>\nconst D = __DATA__;\n</script>\n")
    out, data = str(tmp_path / "page.html"), {"x": [1, 2.5, None], "s": "</script><b>", "u": "1600–2000"}
    pages = {}
    for v in ("a", "b", "c", None):
        curves.write_page(str(template), out, data, v, TITLE=f"T{v}")
        pages[v] = open(out).read()
        assert curves.page_data(out) == data and not os.path.exists(out + ".tmp")
        assert "</script><b>" not in pages[v] and pages[v].count("</script>") == 1  # the data cannot close the script
    assert pages["a"] == ('<h1>Ta</h1>\nonly a\nshared\n<script>\n'
                          'const D = {"x":[1,2.5,null],"s":"<\\/script><b>","u":"1600\\u20132000"};\n</script>\n')
    assert "b or c: Tb" in pages["b"] and "only" not in pages["b"]
    assert "b or c: Tc" in pages["c"] and "only c" in pages["c"] and "only a" not in pages["c"]
    assert "only" not in pages[None] and "b or c" not in pages[None] and "shared" in pages[None]


@pytest.mark.parametrize("template, variant", [("ladder_report.html", "b1"), ("ladder_report.html", "band"), ("opd_report.html", "b1"),
                                               ("opd_report.html", "band"), ("opd_report.html", "matched"),
                                               ("ablation_report.html", None), ("ev_sweep_report.html", None)])
def test_templates_fill_completely(tmp_path, template, variant):
    """Every page variant: no marker line and no placeholder left, the data in place once."""
    out = str(tmp_path / "page.html")
    curves.write_page(template, out, {"k": 1}, variant, BAND="B3", BANDL="b3", RATING="1600–2000")
    page = open(out).read()
    assert not [l for l in page.split("\n") if l.startswith("%%")] and "__" not in page.replace("__proto__", "")
    assert curves.page_data(out) == {"k": 1} and page.count('const D = {"k":1};') == 1
    title = {("ladder_report.html", "b1"): "Chess RL 5B ladder", ("ladder_report.html", "band"): "Chess RL B3 ladder",
             ("opd_report.html", "b1"): "Chess RL vs distillation", ("opd_report.html", "band"): "Chess RL vs distillation B3",
             ("opd_report.html", "matched"): "Chess B3 start-matched RL vs distillation"}.get((template, variant))
    assert title is None or page.count("<title>") == 1 and f"<title>{title}</title>" in page
    if variant == "band":
        assert "chess_rlb_b3full" in page and ("rating 1600–2000" in page) == (template == "opd_report.html")


def test_rls_cell_takes_the_wu10_redo_below_its_budget(tmp_path):
    """rls_report.cell for a 20m-1B cell: the 10-update-warmup rerun (<run>_wu10) below the redo budget (32,768 rollouts
    at 64 rollouts per update), the original 20-step-warmup run from it on."""
    name = P.run_name(4, 8e-5)
    assert name == "20m_1B_noinj_b4x4_n16_lr8e-05" and P.redo_budget(4) == 32768
    step = P.MINIBATCHES * 4 * P.N  # 256 rollouts
    fake_run(tmp_path, name, [[0, 0.20], [32, 0.21], [64, 0.22], [128, 0.23], [256, 0.24]], complete="max_steps")
    fake_run(tmp_path, name + "_wu10", [[0, 0.30], [32, 0.31], [64, 0.32]], complete="max_steps")
    c = rls_report.cell(NoWandb(), str(tmp_path), 4, 8e-5, "20m")
    assert [(v[0], round(v[1])) for v in c["val"]] == [(0, 20), (0, 30), (32 * step, 31), (64 * step, 32), (128 * step, 23), (256 * step, 24)]
    assert c["redo"] == {"status": "done", "to": P.PROMPTS[4][0], "at": 64 * step} and c["best"] == [64 * step, pytest.approx(32)]
    assert c["status"] == "done" and c["rollouts"] == 256 * step
    # a first-grid rate (not rerun) and a size without reruns show their one run
    fake_run(tmp_path, P.run_name(4, 2e-5), [[0, 0.2], [128, 0.25]])
    assert "redo" not in rls_report.cell(NoWandb(), str(tmp_path), 4, 2e-5, "20m")
    fake_run(tmp_path, P.b5_name(4, 8e-5), [[0, 0.4], [128, 0.5]])
    b5 = rls_report.cell(NoWandb(), str(tmp_path), 4, 8e-5, "20m-5b")
    assert P.b5_name(4, 8e-5).endswith("_wu10") and b5["status"] == "running" and [v[0] for v in b5["val"]] == [0, 128 * step]
