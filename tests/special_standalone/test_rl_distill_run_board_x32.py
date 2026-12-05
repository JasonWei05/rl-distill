"""Run board x32 scores (rl-distill-scripts/analysis/run_board): the 2-fold split-sample score on synthetic grades, the
Pareto frontier selection, and the panel data / template fill / whole page end to end on a small plan-dir tree with a fake
S3; also the r2 page with its near-best results file, and the r5 board's run set, which fills gaps from W&B (a fake here)."""

import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import types

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rl-distill-scripts"))

from analysis.run_board import build as B, build_tis_r3, build_tis_r5, cmp_r3, pareto_r3, top5_r3  # noqa: E402

EXTRACT = Path(__file__).resolve().parents[2] / "rl-distill-scripts/paper/extract_snapshots.py"
spec = importlib.util.spec_from_file_location("paper_extract_snapshots_for_board", EXTRACT)
extract_snapshots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract_snapshots)

RL_17 = "q3-1p7b-v2tis-hard-mb128-g16-s42"  # run band `hard` is the paper's Medium
RL_4B = "q3-4b-v2tis-hard-mb64-g16-s42"
OPD = "q3-opdr-4b-hard-mb64-t100-to-1p7b"
RULE_ROOT, OPD_ROOT = "genai/rl-distill/rule-eval", "genai/rl-distill/opd-eval"

# FLOPs of one step with 4 groups of 16, prompt 100, response 400 and 3 mixed groups (1.7B: hand-computed in
# test_rl_distill_run_board_flops.py; 4B: 4 * 729,612,288,000 + 64 * 3,288,596,480,000 + 144 * 4,018,208,768,000) and of
# one OPD step of 32 responses with the same lengths (32 * 10,765,769,113,600)
RL_STEP_17, RL_STEP_4B, OPD_STEP = 333_892_891_443_200, 792_010_686_464_000, 344_504_611_635_200


def log_line(step, val, responses=64.0):
    return (
        f"step:{step} - response_length/mean:400.0 - prompt_length/mean:100.0 - train/reward_group/total/count:4.0"
        f" - train/reward_group/mixed/count:3.0 - train/num_responses_all_generated:{responses}"
        f" - val-core/math/acc/mean@16:{val}"
    )


def write_run(run_dir, lines, **run_json):
    (run_dir / "pod-logs").mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps(run_json))
    (run_dir / "state.json").write_text(json.dumps({"status": "COMPLETED_RECEIPTS"}))
    (run_dir / "pod-logs" / "pod.log").write_text("\n".join(lines) + "\n")


def grades(a, b, questions=4):
    """grades.json rows: `a` of the questions are right on all of samples 1-16, `b` of them on all of samples 17-32."""
    return [{"acc": [int(q < a)] * 16 + [int(q < b)] * 16} for q in range(questions)]


def candidate(root, run, step, **extra):
    name = f"{run}-s{step}"
    return {"step": step, "name": name, "summary_uri": f"s3://scale-ml/{root}/{name}/hard/summary.json", **extra}


def rule_candidate(run, step, optimal):
    return candidate(RULE_ROOT, run, step, run_id=run, optimal=optimal)


class FakeS3:
    def __init__(self, objects):
        self.objects, self.gets = objects, 0

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return self

    def paginate(self, Bucket, Prefix):
        assert Bucket == "scale-ml"
        yield {"Contents": [{"Key": k} for k in self.objects if k.startswith(Prefix)]}

    def get_object(self, Bucket, Key):
        self.gets += 1
        return {"Body": io.BytesIO(json.dumps(self.objects[Key]).encode())}


@pytest.fixture
def board(tmp_path, monkeypatch):
    """A plan-dir tree with one 1.7B RL run, one 4B RL run and one OPD student of the 4B step-100 checkpoint, their x32
    eval plans, and the grades on a fake S3. Yields (plan root, cache dir, fake S3)."""
    for module in (B, cmp_r3, pareto_r3, top5_r3):  # configure() and the tests change module settings: restore them
        for name, value in list(vars(module).items()):
            if not name.startswith("__"):
                monkeypatch.setattr(module, name, value)
    monkeypatch.setattr(cmp_r3, "_SEEDS", {})
    root = tmp_path / "plans"
    rl_log = [log_line(100, 0.3), log_line(200, 0.4)]
    for rid, mb in ((RL_17, 128), (RL_4B, 64)):
        run = dict(difficulty="hard", optimizer_response_batch=mb, prompt_batch=4, gpus=2, allow_borrowing=False)
        write_run(root / build_tis_r3.R3 / "runs" / rid, rl_log, **run)
    for empty in (build_tis_r3.ABL, pareto_r3.SMALLRUNG):
        (root / empty / "runs").mkdir(parents=True)
    opd_dir = root / build_tis_r3.OPDRULE / "opd-runs" / OPD
    write_run(opd_dir, [log_line(100, 0.2, responses=32.0), log_line(200, 0.25, responses=32.0)])
    opd_plan = {"id": OPD, "teacher_run": RL_4B, "teacher_best_step": 100, "teacher_best_score": 0.3,
                "difficulty": "hard", "student": "Qwen/Qwen3-1.7B-Base", "gpus": 2, "run_dir": str(opd_dir)}
    (root / build_tis_r3.OPDRULE / "opd_plan.json").write_text(json.dumps({"runs": [opd_plan]}))

    rule_plan = {"rule": True, "eval_root": f"s3://scale-ml/{RULE_ROOT}", "candidates": [
        rule_candidate(RL_17, 100, optimal=False),
        rule_candidate(RL_17, 200, optimal=True),
        rule_candidate(RL_4B, 100, optimal=True),
        rule_candidate(RL_4B, 200, optimal=False),  # eval not finished: no grades object
        rule_candidate("q3-1p7b-v2tis-hard-mb128-g16-s43", 100, optimal=False),  # not a run of this board: skipped
    ]}
    (root / pareto_r3.PARETO_EVD).mkdir()
    (root / pareto_r3.PARETO_EVD / "plan-rule-test.json").write_text(json.dumps(rule_plan))
    validation = {100: 0.50, 200: 0.60, 250: 0.55, 300: 0.40}  # step 300: eval not finished
    opd_eval = {"run_id": OPD, "kind": "opd", "band": "hard", "size": "1p7b",
                "candidates": [candidate(OPD_ROOT, OPD, step, validation=v) for step, v in validation.items()]}
    eval_root = f"s3://scale-ml/{OPD_ROOT}"
    launched = {"launched_at": "2026-12-02T21:45:00+00:00", "batch": 1, "eval_root": eval_root, "runs": [opd_eval]}
    prepared = {"batch": 2, "eval_root": eval_root, "runs": []}  # not launched: ignored
    (root / pareto_r3.OPD_EVD).mkdir()
    (root / pareto_r3.OPD_EVD / "plan-b1.json").write_text(json.dumps(launched))
    (root / pareto_r3.OPD_EVD / "plan-b2.json").write_text(json.dumps(prepared))

    s3 = FakeS3({
        f"{RULE_ROOT}/{RL_17}-s100/hard/grades.json": grades(1, 2),  # halves 25 / 50, full 37.5
        f"{RULE_ROOT}/{RL_17}-s200/hard/grades.json": grades(3, 3),  # 75 / 75, full 75
        f"{RULE_ROOT}/{RL_4B}-s100/hard/grades.json": grades(4, 3),  # 100 / 75, full 87.5
        f"{RULE_ROOT}/{RL_4B}-s100/hard/summary.json": {},
        f"{OPD_ROOT}/{OPD}-s100/hard/grades.json": grades(3, 1),  # 75 / 25, full 50
        f"{OPD_ROOT}/{OPD}-s200/hard/grades.json": grades(2, 2),  # 50 / 50, full 50
        f"{OPD_ROOT}/{OPD}-s250/hard/grades.json": grades(1, 4),  # 25 / 100, full 62.5
    })
    monkeypatch.setattr(top5_r3, "s3", s3)
    return root, tmp_path / "cache", s3


def test_split_sample_score(board):
    root, cache_dir, s3 = board
    B.configure(root, cache_dir)
    res, done, total = top5_r3.results([pareto_r3.OPD_EVD])
    assert (done, total) == (3, 4)
    # Step 100 is best on samples 1-16 (75) and scores 25 on 17-32; step 250 is best on 17-32 (100) and scores 25 on
    # 1-16. The split-sample score is their mean, 25; the best full-x32 score of the same three checkpoints is 62.5.
    candidates = [{"step": 100, "val": 50.0, "x32": 50.0}, {"step": 200, "val": 60.0, "x32": 50.0},
                  {"step": 250, "val": 55.0, "x32": 62.5}]
    assert res == {OPD: {
        "kind": "opd", "band": "hard", "size": "1p7b", "n": 3, "n_total": 4,
        "split": 25.0, "split_steps": [100, 250], "max": 62.5, "max_step": 250, "median": 50.0,
        "bestval_step": 200, "bestval_val": 60.0, "bestval_x32": 50.0, "candidates": candidates, "training": None,
    }}
    assert s3.gets == 3
    assert top5_r3.results([pareto_r3.OPD_EVD])[0] == res
    assert s3.gets == 3  # grades are read from <cache dir>/grades the second time
    assert len(list((cache_dir / "grades").iterdir())) == 3


def test_frontier_selection():
    def point(x, a, b, step, mb):
        return {"x": x, "a": a, "b": b, "step": step, "mb": mb}

    pts = [point(1.0, 10, 12, 100, 64), point(2.0, 30, 14, 200, 64), point(0.5, 8, 9, 100, 16),
           point(3.0, 20, 25, 400, 256)]
    assert pareto_r3.frontier(pts) == [
        [0.5, 8.5, 100, 16, 100, 16],  # only the cheapest checkpoint is within budget
        [1.0, 11.0, 100, 64, 100, 64],
        [2.0, 22.0, 200, 64, 200, 64],  # (14 + 30) / 2
        # at 3.0 the pick on samples 1-16 is still mb 64 @200 (30, scores 14 on 17-32); the pick on 17-32 is mb 256 @400
        # (25, scores 20 on 1-16). The estimate (14 + 20) / 2 = 17 is below the best full-x32 score, 22.5.
        [3.0, 17.0, 200, 64, 400, 256],
    ]


def test_panels_and_template_fill(board, monkeypatch):
    root, cache_dir, s3 = board
    build_tis_r3.configure(root, cache_dir)
    cache = {}
    rl, op = cmp_r3.collect(B, cache)
    panels_json = cache_dir / "panels.json"
    monkeypatch.setattr(pareto_r3, "PANELS_JSON", panels_json)
    html = pareto_r3.section_html(rl, op, cache)

    assert "@@" not in html
    assert "<b>3 / 4 evals done</b>" in html
    assert '<tr><td>Medium</td><td>mb 64 @100 <span class="cmp-sub">0.08 EF · 87.5</span></td></tr>' in html
    start = html.index("const P=") + len("const P=")
    embedded, _ = json.JSONDecoder().raw_decode(html[start:])
    panels = json.loads(panels_json.read_text())
    assert embedded == panels

    student, teacher = panels
    assert (student["title"], student["size"]) == ("1.7B student · Medium", "1p7b")
    assert (teacher["title"], teacher["size"]) == ("4B teacher · Medium", "4b")
    # each checkpoint sits at its own cumulative RL FLOPs: 100 and 200 identical steps
    assert student["pts"] == [
        {"mb": 128, "step": 100, "x": round(100 * RL_STEP_17 / 1e18, 2), "val": 30.0, "full": 37.5, "rank": 1},
        {"mb": 128, "step": 200, "x": round(200 * RL_STEP_17 / 1e18, 2), "val": 40.0, "full": 75.0, "rank": 1},
    ]
    assert student["front"] == [[0.0334, 37.5, 100, 128, 100, 128], [0.0668, 75.0, 200, 128, 200, 128]]
    assert teacher["pts"] == [{"mb": 64, "step": 100, "x": 0.08, "val": 30.0, "full": 87.5, "rank": 1}]
    assert teacher["opd"] == []
    # the student sits at the teacher's RL FLOPs to step 100 plus its own OPD FLOPs to its best-validation step (200)
    (opd,) = student["opd"]
    assert opd == {"t": "4B", "tmb": 64, "tstep": 100, "x4": False, "y": 25.0, "n": 3, "nt": 4,
                   "x": pytest.approx((100 * RL_STEP_4B + 200 * OPD_STEP) / 1e18, rel=1e-12),
                   "tf": pytest.approx(100 * RL_STEP_4B / 1e18, rel=1e-12)}


def test_cli_writes_panels_and_snapshot(board, monkeypatch):
    root, cache_dir, s3 = board
    panels_json, snapshot_json = cache_dir.parent / "panels.json", cache_dir.parent / "snapshot.json"
    argv = ["pareto_r3", "--plan-root", str(root), "--cache-dir", str(cache_dir), "--panels-json", str(panels_json),
            "--snapshot-json", str(snapshot_json), "--note", "two runs still training"]
    monkeypatch.setattr(sys, "argv", argv)
    pareto_r3.main()
    assert s3.gets == 6
    snap = json.loads(snapshot_json.read_text())
    rows = [line for line in snapshot_json.read_text().splitlines() if line.startswith('  {"run": ')]
    assert len(rows) == 3  # one line per RL run and per OPD student
    assert snap["panels"] == json.loads(panels_json.read_text())
    assert (snap["note"], snap["rule_evals_done"], snap["rule_evals_total"]) == ("two runs still training", 3, 4)

    student_run, teacher_run = snap["runs"]
    assert student_run == {
        "run": RL_17, "model": "Qwen3-1.7B-Base", "band": "hard", "band_name": "Medium", "mb": 128,
        "prompts_per_step": 4,  # the run record's prompt_batch
        "checkpoints": [
            {"step": 100, "ef": 100 * RL_STEP_17 / 1e18, "val": 30.0, "x32": 37.5, "x32_a": 25.0, "x32_b": 50.0,
             "optimal": False},
            {"step": 200, "ef": 200 * RL_STEP_17 / 1e18, "val": 40.0, "x32": 75.0, "x32_a": 75.0, "x32_b": 75.0,
             "optimal": True},
        ],
        "split_x32": 75.0,
    }
    assert [teacher_run[k] for k in ("run", "model", "mb", "prompts_per_step")] == [RL_4B, "Qwen3-4B-Base", 64, 4]
    checkpoints = [(c["step"], c["ef"], c["x32"]) for c in teacher_run["checkpoints"]]
    assert checkpoints == [(100, 100 * RL_STEP_4B / 1e18, 87.5)]
    assert snap["opd_runs"] == [{
        "run": OPD, "student_model": "Qwen3-1.7B-Base", "band": "hard", "band_name": "Medium", "teacher_run": RL_4B,
        "teacher_mb": 64, "teacher_step": 100, "x4": False, "split_x32": 25.0, "evals_done": 3, "evals_total": 4,
        "teacher_ef": pytest.approx(100 * RL_STEP_4B / 1e18, rel=1e-12),
        "total_ef": pytest.approx((100 * RL_STEP_4B + 200 * OPD_STEP) / 1e18, rel=1e-12),
    }]

    pareto_r3.main()  # the parse cache and the grade cache are reused
    assert s3.gets == 6
    assert json.loads(snapshot_json.read_text())["runs"] == snap["runs"]


def test_prompt_batch_is_read_from_the_run_record_in_any_rl_plan_directory(board):
    root, cache_dir, _ = board
    B.configure(root, cache_dir)
    r4_run, smallest_rung = "q3-4b-v2tis-easy-mb64-g16-s42", "q3-4b-v2tis-hard-mb16-g16-s42"
    write_run(root / build_tis_r3.R4 / "runs" / r4_run, [], prompt_batch=8)
    write_run(root / pareto_r3.SMALLRUNG / "runs" / smallest_rung, [], prompt_batch=2)
    assert [pareto_r3._prompt_batch(rid) for rid in (RL_17, r4_run, smallest_rung)] == [4, 8, 2]
    with pytest.raises(KeyError, match="q3-4b-v2tis-hard-mb16-g16-s43"):  # a run of no plan directory: not a silent None
        pareto_r3._prompt_batch("q3-4b-v2tis-hard-mb16-g16-s43")


def test_r2_page_reads_the_near_best_results_from_the_plan_root(board, tmp_path):
    """build.py with its own run set (the r2 IcePop sweep, 36 finished runs): the near-best checkpoint x32 results in
    <plan root>/run-board/topk_results.json are the scatter points and the rows of the re-evaluation table."""
    root, cache_dir, _ = board
    B.configure(root, cache_dir)
    for _, _, _, plan_dir in B.ABL:  # the objective-comparison plan dirs; the sweep's own is one of them
        (root / plan_dir / "runs").mkdir(parents=True)
    log = [log_line(100, 0.3), "EARLY_STOPPING_STATE_SAVED step=100 best=0.3 best_step=100 misses=0"]
    for size, _, batches in B.SIZES:
        for band, *_ in B.BANDS:
            for mb in batches:
                run = dict(difficulty=band, optimizer_response_batch=mb, gpus=2, allow_borrowing=False)
                write_run(B.SWEEP / "runs" / f"q3-{size}-v2ip-{band}-mb{mb}-g16-s42", log, **run)
    rl, opd = "q3-1p7b-v2ip-hard-mb128-g16-s42", "q3-opd-4b-hard-mb64-to-1p7b"
    result = {"band": "hard", "n": 3, "split": 25.0, "best_ckpt": 50.0, "best_step": 100, "max": 62.5, "max_step": 250,
              "median": 50.0, "candidates": [{"step": 100, "x32": 50.0}, {"step": 250, "x32": 62.5}]}
    (root / "run-board").mkdir()
    results = {rl: dict(result, kind="rl"), opd: dict(result, kind="opd")}
    (root / "run-board" / "topk_results.json").write_text(json.dumps(results))

    out = tmp_path / "board.html"
    B.build(out)
    page = out.read_text()
    assert not re.findall(r"%%\w+%%", page)
    scatter, _ = json.JSONDecoder().raw_decode(page, page.index("const SCATTER=") + len("const SCATTER="))
    hard = scatter["rows"][1]["panels"][2]  # student 1.7B, band Hard
    assert hard == {"title": "Hard", "pending": 2, "pts": [  # the two runs without a re-evaluation are not drawn
        {"x": 100 * RL_STEP_17, "k": 0, "label": "direct RL, mb 128", "step": 100, "val": 0.3,
         "detail": "RL best @ step 100", "y": 0.25, "eval": True, "p32": None, "best32": 0.5, "n": 3}]}
    assert "<tr><td>RL 1.7B hard · mb 128</td><td>3</td><td>50.00 " in page
    assert "<tr><td>OPD 4B → 1.7B hard · teacher mb 64</td><td>3</td><td>50.00 " in page
    assert "RL (1 runs): split − best-ckpt -25.00, max − best-ckpt +12.50" in page and "not computed yet" not in page


def test_board_page_builds_from_the_tracked_templates(board, monkeypatch, tmp_path):
    """build_tis_r3 on the synthetic tree with the templates in analysis/run_board/templates: every placeholder is filled,
    and paper/extract_snapshots.py finds the page's four data blocks."""
    root, cache_dir, s3 = board
    for _, _, _, plan_dir in B.ABL:  # the objective-comparison plan dirs: no runs
        (root / plan_dir / "runs").mkdir(parents=True)
    top5_root = "genai/rl-distill/top5-eval"  # an earlier top-5 x32 eval of the 1.7B run
    top5_run = {"run_id": RL_17, "kind": "rl", "band": "hard", "size": "1p7b",
                "candidates": [candidate(top5_root, RL_17, 100, validation=0.3), candidate(top5_root, RL_17, 200, validation=0.4)]}
    top5_plan = {"launched_at": "2026-11-18T00:00:00+00:00", "batch": 1, "eval_root": f"s3://scale-ml/{top5_root}", "runs": [top5_run]}
    (root / top5_r3.EVDS[0]).mkdir()
    (root / top5_r3.EVDS[0] / "plan-b1.json").write_text(json.dumps(top5_plan))
    s3.objects[f"{top5_root}/{RL_17}-s100/hard/grades.json"] = grades(1, 2)
    s3.objects[f"{top5_root}/{RL_17}-s200/hard/grades.json"] = grades(3, 3)

    out, pareto_json = tmp_path / "board.html", tmp_path / "pareto.json"
    argv = ["build_tis_r3", str(out), "--plan-root", str(root), "--cache-dir", str(cache_dir), "--pareto-json", str(pareto_json)]
    monkeypatch.setattr(sys, "argv", argv)
    build_tis_r3.main()
    page = out.read_text()
    assert not re.findall(r"%%\w+%%|@@\w+@@|<!--CMP-->", page) and "unavailable this refresh" not in page

    snapshots = extract_snapshots.math_board(page)
    assert snapshots["math_rule_pareto.json"] == json.loads(pareto_json.read_text())
    assert [p["title"] for p in snapshots["math_rule_pareto.json"]] == ["1.7B student · Medium", "4B teacher · Medium"]
    (matched,) = snapshots["math_top5.json"]  # `const P0=`: RL and OPD validation curves against FLOPs
    assert matched["title"] == "1.7B student · Medium" and [r["mb"] for r in matched["rl"]] == [128]
    assert [(o["t"], o["tmb"], o["tstep"], o["best"], o["step"]) for o in matched["opd"]] == [("4B", 64, 100, 25.0, 200)]
    # the page has two `const P=`: the top-5 block (step 200 is the best of the two candidates on both halves: 75), then the Pareto
    (top5,), pareto = (json.JSONDecoder().raw_decode(page, m.end())[0] for m in re.finditer("const P=", page))
    assert pareto == snapshots["math_rule_pareto.json"]
    assert [(p["k"], p["id"], p["y"], p["n"], p["nt"]) for p in top5["pts"]] == [("rl", RL_17, 75.0, 2, 2)]
    assert snapshots["math_curves_steps.json"][RL_17] == [[100, 0.3], [200, 0.4]]
    assert snapshots["math_curvesf.json"][RL_4B] == [[100, float("%.4g" % (100 * RL_STEP_4B)), 0.3],
                                                      [200, float("%.4g" % (200 * RL_STEP_4B)), 0.4]]


class FakeWandb:
    """wandb.Api().run(path).history(keys=...): the logged rows that have every requested key."""

    def __init__(self, rows):
        self.rows, self.paths = rows, []

    def Api(self, timeout):
        return self

    def run(self, path):
        self.paths.append(path)
        return self

    def history(self, keys, samples, pandas):
        return [row for row in self.rows if all(k in row for k in keys)]


def test_r5_run_set_fills_from_wandb_and_reads_early_stopping_from_s3(board, monkeypatch, capsys):
    root, cache_dir, s3 = board
    rid, checkpoints = "q3-1p7b-v2tis-veryhard-mb128-g16-s42", "genai/rl-distill/r5/checkpoints/run"
    run = dict(difficulty="veryhard", optimizer_response_batch=128, gpus=2, allow_borrowing=True, wandb_run_id="wb-id",
               checkpoint_s3_uri=f"s3://scale-ml/{checkpoints}")
    write_run(root / build_tis_r5.R5 / "runs" / rid, [log_line(100, 0.3)], **run)  # the pod log has step 100 only
    s3.objects[f"{checkpoints}/latest_checkpointed_iteration.txt"] = 100
    stopping = {"last_observed_step": 100, "best_score": 0.3, "best_step": 100, "non_improving_rounds": 2}
    s3.objects[f"{checkpoints}/global_step_100/validation_early_stopping.json"] = {"state": stopping}
    flop_row = {"response_length/mean": 400.0, "prompt_length/mean": 100.0, "train/reward_group/total/count": 4.0,
                "train/reward_group/mixed/count": 3.0, "train/num_responses_all_generated": 64.0}
    wandb = FakeWandb([{"_step": 50, "val-core/math/acc/mean@16": 0.2}, {"_step": 100, "val-core/math/acc/mean@16": 0.9},
                       {"_step": 50, **flop_row}, {"_step": 100, **flop_row}, {"_step": 75, **flop_row, "prompt_length/mean": None}])
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    build_tis_r5.configure(root, cache_dir)

    filled = build_tis_r5.sweep_runs({})[rid]
    assert wandb.paths == ["rl-distill/DAPO/wb-id"]
    assert filled["val"] == [(50, 0.2), (100, 0.3)]  # W&B fills step 50; the pod log wins at step 100
    assert filled["cum"] == {step: step * RL_STEP_17 for step in range(1, 101)}  # FLOP rows come from W&B
    assert filled["flops"] == [[50, 50 * RL_STEP_17, 0.2], [100, 100 * RL_STEP_17, 0.3]]
    assert (filled["es"], filled["step"]) == ([100, 0.3, 100, 2], 100)
    assert sorted(json.loads((cache_dir / "board_wandb_cache.json").read_text())[rid]["rows"]) == ["100", "50"]

    def offline(timeout):
        raise ConnectionError("offline")
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(Api=offline))
    assert build_tis_r5.sweep_runs({})[rid] == filled  # W&B unreachable: the rows cached in <cache dir> are used
    (cache_dir / "board_wandb_cache.json").unlink()
    bare = build_tis_r5.sweep_runs({})[rid]  # no cache either: the pod log's validation, no FLOPs
    assert (bare["val"], bare["cum"], bare["flops"], bare["es"]) == ([(100, 0.3)], {}, [], [100, 0.3, 100, 2])
    assert capsys.readouterr().out.count(f"WANDB_FILL_FAILED {rid} offline") == 2
