"""The out-of-distribution evaluation's host side: plans/ood_plan.py's pods and ood_eval.py's CLI and result names,
reports/ood_points.py's frontiers."""
import ood_eval
from plans import ood_plan
from reports import ood_points


def test_plans_cover_every_checkpoint_once_and_parse():
    pts = [{"size": s, "ckpt": f"runs/d/rls/{s}_run/ckpts/r{i:08d}"} for s in ("10m", "100m") for i in range(95)]
    pts.append(dict(pts[0]))  # a checkpoint on two pages is evaluated once
    made = ood_plan.plans(pts, "t5")
    assert sorted(made) == ["chess-ood-t5-100m-j00", "chess-ood-t5-100m-j01", "chess-ood-t5-100m-j02", "chess-ood-t5-10m-j00"]
    seen = [c for p in made.values() for c in p["jobs"][0]["inputs"]]
    assert sorted(seen) == sorted({p["ckpt"] for p in pts})
    for p in made.values():
        (job,) = p["jobs"]
        a = ood_eval.parser().parse_args(job["cmds"][0][1:])
        assert a.ckpt == job["inputs"] and a.out == job["run"] and a.n == 32 and len(a.data) == 3 and job["gpus"] == 1


def test_out_name():
    assert ood_eval.out_name("runs/d/rls/x/ckpts/r00000064") == "runs__d__rls__x__ckpts__r00000064.json"


def test_frontiers():
    assert ood_points.records([(2, 5.0, "b"), (1, 4.0, "a"), (3, 4.5, "c"), (2, 6.0, "d")]) == [(1, 4.0, "a"), (2, 6.0, "d")]
    runs = [{"name": "p_s500", "teacher": "20m", "student": "10m", "ttf": 100.0, "curve": [[0, 0, 1.0], [25, 10.0, 3.0], [50, 20.0, 2.0]]},
            {"name": "q_s500", "teacher": "20m", "student": "10m", "ttf": 50.0, "curve": [[0, 0, 1.0], [25, 70.0, 2.5]]}]
    assert sorted((r["name"], step) for r, step, _, _ in ood_points.opd_points(runs)) == [("p_s500", 25), ("q_s500", 25)]
