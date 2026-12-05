#!/usr/bin/env python3
"""Read-only experiment reporting for the six distilled-1.7B RL/OPD runs.

With --refresh, read current W&B curves and completed evaluation summaries from
S3. Never launch, stop, or change a training/evaluation job. Raw caches and a
JSON ledger accompany the Markdown report and validation-curve PNG.
"""

import argparse
import datetime
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / ".scale_train_supervisors/d06-grid-20261101"
PLAN = ROOT / "rl-distill-scripts/docs/QWEN3_DISTILLED_1P7B_RL_VS_OPD.plan.json"
INIT_CACHE = ROOT / ".scale_train_supervisors/q3-0p6bbase-dist-1p7b-20261030-g2-streaming-r4/final_eval_summaries.json"
INIT_ROOT = "s3://scale-ml/genai/rl-distill/qwen3-0p6b-base-distill-evals-v1/q0p6b-base-all-to-q1p7b-bs128-s1000-lr2e-6"
ENTITY = "egarcial-cmu"
VAL = "val-core/math/acc/mean@16"
SCALARS = [VAL, "response_length/mean", "prompt_length/mean", "train/acc_mean",
           "train/reward_group/all_zero/count", "train/reward_group/all_one/count",
           "train/reward_group/mixed/count", "train/num_responses_all_generated",
           "timing_s/step", "timing_s/gen", "timing_s/update_actor", "timing_s/teacher",
           "actor/grad_norm", "actor/pg_loss", "actor/lr"]
LABELS = {"rl": "Distilled 1.7B: direct RL", "opd": "Distilled 1.7B: OPD v1",
          "original_base_rl": "Original 1.7B base: direct RL",
          "original_base_opd_v1": "Original 1.7B base: OPD v1"}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def validation_summary(history):
    """Select the raw maximum, including initialization; ties use earliest step."""
    rows = {}
    for row in history:
        if row.get(VAL) is None:
            continue
        step, score = row["_step"], float(row[VAL])
        if type(step) is not int or step < 0 or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("invalid validation observation")
        if step in rows and rows[step] != score:
            raise ValueError("conflicting validation observations at the same step")
        rows[step] = score
    if not rows:
        return None
    best = min(rows, key=lambda s: (-rows[s], s))
    latest = max(rows)
    return {"best_step": best, "best_accuracy_pct": 100 * rows[best],
            "latest_step": latest, "latest_accuracy_pct": 100 * rows[latest],
            "initial_accuracy_pct": 100 * rows[0] if 0 in rows else None,
            "curve": [{"step": s, "accuracy_pct": 100 * rows[s]} for s in sorted(rows)]}


def evaluation_row(summary, *, band, label, source_uri, expected_source=None, roles=()):
    """Only actual 32-sample summaries can populate pass@k columns."""
    if summary.get("band") != band or summary.get("questions") != 300 or summary.get("n") != 32:
        raise ValueError("evaluation difficulty/sample-count mismatch")
    if expected_source is not None and summary.get("source") != expected_source:
        raise ValueError("evaluation checkpoint mismatch")
    scores = {str(k): summary["pass_at_k"][str(k)] for k in (1, 2, 4, 8, 16, 32)}
    values = list(scores.values())
    if any(not math.isfinite(v) or not 0 <= v <= 100 for v in values) or values != sorted(values):
        raise ValueError("invalid pass@k values")
    nll = summary.get("own_nll", {})
    if nll.get("tokens", 0) <= 0 or nll.get("sequences") != 2400 or not math.isfinite(nll.get("nll_per_token", float("nan"))):
        raise ValueError("missing or invalid own-sample NLL")
    return {"label": label, "band": band, "roles": list(roles), "source_uri": source_uri,
            "checkpoint_source": summary.get("source"), "pass_at_k_pct": scores,
            "own_nll_nats_per_token": nll["nll_per_token"], "own_nll_tokens": nll["tokens"],
            "mean_response_tokens": summary["mean_response_len"], "truncation_fraction": summary["trunc_frac"]}


def refresh(plan, cache_path):
    import boto3
    import wandb
    from dotenv import load_dotenv
    from botocore.config import Config

    sys.path.insert(0, str(ROOT / "rl-distill-scripts/scale_train"))
    from watch_qwen3_distilled_1p7b_evals import EVAL_ROOT, read_json, summaries_complete

    load_dotenv(ROOT / ".env")
    api = wandb.Api(timeout=30)
    s3 = boto3.Session(profile_name="ml-worker").client("s3", config=Config(connect_timeout=10, read_timeout=20, retries={"max_attempts": 2}))
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {"runs": {}, "evaluations": []}
    errors = []
    status = json.loads((GRID / "latest_status.json").read_text())
    live = {r["id"]: r for r in status["runs"]}
    for run in plan["runs"]:
        if live.get(run["id"], {}).get("status") == "QUEUED":
            continue
        try:
            remote = api.run(f"{ENTITY}/DAPO/{run['wandb_run_id']}")
            rows = {}
            # One metric/query preserves history across W&B resumes.
            for key in SCALARS:
                for row in remote.history(keys=[key], samples=100000, pandas=False):
                    if row.get(key) is not None:
                        step = int(row["_step"])
                        value = float(row[key])
                        if not math.isfinite(value):
                            raise ValueError(f"nonfinite {key} at step {step}")
                        rows.setdefault(step, {"_step": step})[key] = value
            cache["runs"][run["id"]] = {"observed_at": now(), "wandb_path": f"{ENTITY}/DAPO/{run['wandb_run_id']}",
                                        "state": remote.state, "history": [rows[s] for s in sorted(rows)]}
        except Exception as error:
            errors.append({"run": run["id"], "stage": "history", "error": f"{type(error).__name__}: {error}"})
        write_json(cache_path, cache)

    evaluations = []
    baseline_cache = json.loads(INIT_CACHE.read_text())
    for band in ("easy", "medium", "hard"):
        for role, label in [("teacher", "0.6B base teacher"), ("step_0", "Original 1.7B base"),
                            ("step_1000", "Distilled 1.7B initialization")]:
            key = f"{role}/{band}/summary.json"
            # Preserve original summaries verbatim alongside the derived report.
            summary = read_json(s3, f"{INIT_ROOT}/{key}")
            if summary is None:
                raise ValueError(f"missing baseline summary: {key}")
            if summary != baseline_cache[key]:
                raise ValueError(f"baseline summary changed since completion audit: {key}")
            evaluations.append(evaluation_row(summary, band=band, label=label, source_uri=f"{INIT_ROOT}/{key}", roles=[role]))
    for run in plan["runs"]:
        manifest_path = ROOT / f".scale_train_supervisors/q3-d06-eval-{run['id']}-v1/tasks.json"
        if not manifest_path.exists():
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
            if not summaries_complete(s3, run, manifest):
                continue
            for task in manifest["tasks"]:
                uri = f"{EVAL_ROOT}/{run['id']}/{task['name']}/{task['band']}/summary.json"
                summary = read_json(s3, uri)
                evaluations.append(evaluation_row(summary, band=task["band"], label=task["name"],
                    source_uri=uri, expected_source=task["source"], roles=task["roles"]))
                write_json(cache_path.parent / "eval_summaries" / run["id"] / f"{task['name']}.json", summary)
        except Exception as error:
            errors.append({"run": run["id"], "stage": "evaluation", "error": f"{type(error).__name__}: {error}"})
    cache.update(observed_at=now(), evaluations=evaluations, observation_errors=errors)
    write_json(cache_path, cache)
    return cache


def build_ledger(plan, cache, status, references):
    live = {r["id"]: r for r in status["runs"]}
    runs = []
    for run in plan["runs"]:
        observed = cache.get("runs", {}).get(run["id"], {})
        history = observed.get("history", [])
        training_steps = [row["_step"] for row in history if row.get("actor/grad_norm") is not None]
        runs.append({"id": run["id"], "arm": run["arm"], "band": run["difficulty"],
                     "job_id": live.get(run["id"], {}).get("job_id"),
                     "job_status": live.get(run["id"], {}).get("status", "UNKNOWN"),
                     "history_observed_at": observed.get("observed_at"),
                     "last_logged_training_step": max(training_steps) if training_steps else None,
                     "validation": validation_summary(history)})
    controls = []
    for run in references["runs"]:
        controls.append({"arm": run["arm"], "band": run["band"], "wandb_path": run["wandb_path"],
                         "validation": validation_summary([{"_step": r["step"], VAL: r["mean_at_16"]} for r in run["history"]])})
    return {"generated_at": now(), "status_observed_at": status["observed_at"], "runs": runs,
            "references": controls, "evaluations": cache.get("evaluations", []),
            "observation_errors": cache.get("observation_errors", []),
            "flops_status": "Pending per-step trace-length ledger; steps are not compute matched."}


def compute_comparison(ledger):
    """Pair validation with exact-step compute; never interpolate across missing data.

    Pipeline cost charges one shared initialization per new model and the full
    frozen-teacher RL phase per OPD model. It does not amortize a teacher across
    multiple students. An incomplete teacher ledger cannot supply a sunk cost.
    """
    compute = ledger.get("compute", {})
    phases = compute.get("runs", {})
    initial = compute.get("shared_initial_distillation")
    initial_cost = initial["total_flops"] if initial and initial["verified_training_steps"] == 1000 else None
    curves = []
    for run in ledger["runs"] + ledger["references"]:
        if run["validation"] is None:
            continue
        reference = run["arm"].startswith("original_")
        arm = "rl" if run["arm"].endswith("rl") else "opd"
        name = (f"teacher-{run['band']}" if arm == "rl" else f"original-opd-{run['band']}") if reference else run["id"]
        phase = phases.get(name)
        if phase is None:
            continue
        if phase["band"] != run["band"] or phase["arm"] != arm:
            raise ValueError("compute/validation run identity mismatch")
        by_step = {r["step"]: r for r in phase["steps"]}
        through = phase["counted_through_step"]
        if sorted(by_step) != list(range(1, through + 1)):
            raise ValueError("compute ledger is not a contiguous prefix")
        teacher_costs = {"essential": 0.0, "all_samples": 0.0}
        if arm == "opd":
            teacher = phases.get(f"teacher-{run['band']}")
            if (teacher is None or not teacher["steps"] or teacher.get("limit") is None
                    or teacher["counted_through_step"] != teacher["limit"]
                    or teacher["steps"][-1]["step"] != teacher["limit"]):
                teacher_costs = None
            else:
                teacher_costs = {k: teacher["steps"][-1][f"cumulative_{k}"] for k in teacher_costs}
        points, missing = [], []
        for val in run["validation"]["curve"]:
            step = val["step"]
            if step != 0 and step not in by_step:
                missing.append(step)
                continue
            point = dict(val)
            for convention in ("essential", "all_samples"):
                phase_cost = by_step[step][f"cumulative_{convention}"] if step else 0.0
                point[f"phase_{convention}_flops"] = phase_cost
                start_cost = 0.0 if reference else initial_cost
                point[f"pipeline_{convention}_flops"] = (
                    start_cost + teacher_costs[convention] + phase_cost
                    if start_cost is not None and teacher_costs is not None else None
                )
            points.append(point)
        curves.append({"id": name, "arm": run["arm"], "band": run["band"], "points": points,
                       "omitted_validation_steps": missing, "phase_observed_at": phase["observed_at"]})
    return curves


def render_compute(ledger, output):
    """Show student-phase and unamortized pipeline views of the same observations."""
    import matplotlib.pyplot as plt

    curves = ledger.get("compute_comparison", [])
    if not any(any(p["step"] > 0 for p in r["points"]) for r in curves):
        return None
    path = output.with_name(output.name + "_flops").with_suffix(".png")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for row, view in enumerate(("phase", "pipeline")):
        for band, ax in zip(("easy", "medium", "hard"), axes[row]):
            for run in curves:
                if run["band"] != band:
                    continue
                key = f"{view}_essential_flops"
                points = [p for p in run["points"] if p[key] is not None]
                if not points:
                    continue
                arm = run["arm"]
                reference = arm.startswith("original_")
                ax.plot([p[key] / 1e18 for p in points], [p["accuracy_pct"] for p in points],
                        color="tab:blue" if arm.endswith("rl") else "tab:orange",
                        linestyle="--" if reference else "-", alpha=0.5 if reference else 1,
                        marker=None if reference else "o", markersize=3,
                        label=LABELS[arm])
            ax.set(title=f"DeepScaleR {band}", ylabel="Validation mean accuracy (%)",
                   xlabel="Training phase (EFLOP)" if view == "phase" else
                   "Initialization + teacher RL + student training (EFLOP)")
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.2)
    handles = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles[label] = handle
    fig.legend(handles.values(), handles.keys(), loc="lower center", bbox_to_anchor=(0.5, 0.045),
               ncol=2, frameon=False)
    fig.suptitle("Distilled 1.7B: direct RL vs 1.7B RL-teacher OPD v1 — compute comparison")
    fig.text(0.5, 0.022, "Essential FLOPs; validation excluded. Bottom row charges each new model its initialization,"
             " and each OPD model its full teacher RL cost.", ha="center", fontsize=9)
    fig.text(0.5, 0.003, "Only exact-step compute/validation pairs are shown. Historical RL curves stop at the frozen"
             " teacher checkpoints; new runs are in progress.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def render(ledger, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for band, ax in zip(("easy", "medium", "hard"), axes):
        for run in ledger["references"] + ledger["runs"]:
            if run["band"] != band or run["validation"] is None:
                continue
            curve = run["validation"]["curve"]
            arm = run["arm"]
            reference = arm.startswith("original_")
            color = "tab:blue" if arm.endswith("rl") else "tab:orange"
            ax.plot([r["step"] for r in curve], [r["accuracy_pct"] for r in curve],
                    color=color, linestyle="--" if reference else "-", alpha=0.45 if reference else 1,
                    marker="o" if len(curve) == 1 else None, label=LABELS.get(arm, arm))
        ax.set(title=f"DeepScaleR {band}", xlabel="Training step", ylabel="Validation mean accuracy (%)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.2)
    handles = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles[label] = handle
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Distilled 1.7B: direct RL vs 1.7B RL-teacher on-policy distillation v1")
    fig.tight_layout(rect=(0, 0.13, 1, 0.93))
    fig.savefig(output.with_suffix(".png"), dpi=170)
    plt.close(fig)
    compute_plot = render_compute(ledger, output)

    lines = ["# Distilled 1.7B: RL versus OPD v1", "", f"Generated {ledger['generated_at']}; job status checked {ledger['status_observed_at']}.", "",
             "All new runs start independently from the 0.6B-base → 1.7B off-policy step-1000 checkpoint. OPD uses the frozen original-1.7B RL teachers. All new jobs use two H100s, high priority, borrowing false.", "",
             "Validation uses 300 questions ×16 responses. Mean accuracy estimates single-sample accuracy; it is not pass@16. Best below means the raw maximum observed so far, including step 0. W&B may trail worker logs by one step. Job state describes the training job; audited final sampled evaluations are listed separately below.", "",
             "| Run | Job state | Logged training step | Latest validation (% / step) | Best validation (% / step) |", "|---|---|---:|---:|---:|"]
    for run in ledger["runs"]:
        val = run["validation"]
        latest = f"{val['latest_accuracy_pct']:.2f} / {val['latest_step']}" if val else "Pending"
        best = f"{val['best_accuracy_pct']:.2f} / {val['best_step']}" if val else "Pending"
        step = run["last_logged_training_step"]
        lines.append(f"| {run['id']} | {run['job_status']} | {step if step is not None else '—'} | {latest} | {best} |")
    lines += ["", f"![Validation curves]({output.with_suffix('.png').name})", "", "## Actual pass@k evaluations", "",
              "32 samples per validation question. These questions are disjoint from training but are also used for checkpoint selection; this is not an independent test set. Rows appear once their evaluation summaries pass identity and protocol checks. Own-sample NLL is an entropy estimate in nats/token, not exact full-vocabulary entropy.", "",
              "| Model/checkpoint | Difficulty | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 | pass@32 | Own-sample NLL |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in ledger["evaluations"]:
        scores = " | ".join(f"{row['pass_at_k_pct'][str(k)]:.2f}" for k in (1, 2, 4, 8, 16, 32))
        lines.append(f"| {row['label']} | {row['band']} | {scores} | {row['own_nll_nats_per_token']:.4f} |")
    lines += ["", "### Response length and truncation", "",
              "These diagnostics use all 32 sampled responses per question. Own-sample NLL above uses eight responses per question. The response limit is 8,192 tokens.", "",
              "| Model/checkpoint | Difficulty | Mean response tokens | Truncated responses (%) |",
              "|---|---|---:|---:|"]
    for row in ledger["evaluations"]:
        lines.append(f"| {row['label']} | {row['band']} | {row['mean_response_tokens']:.1f} | {100 * row['truncation_fraction']:.2f} |")
    lines += ["", "## Compute and interpretation", "", ledger["flops_status"], ""]
    if ledger.get("compute"):
        lines += ["Essential accounting follows the earlier figure's idealized mixed-correctness-only RL training convention. The second column includes every RL training sample. Both exclude validation, padding, checkpoint recomputation and old-log-probability recomputation; these are algorithmic estimates, not hardware measurements. One EFLOP is 10^18 FLOPs.", "",
                  "| Phase | Counted through step | Essential EFLOP | All-sample EFLOP |", "|---|---:|---:|---:|"]
        for name, run in ledger["compute"]["runs"].items():
            if not run["steps"]:
                continue
            last = run["steps"][-1]
            lines.append(f"| {name} | {run['counted_through_step']} | {last['cumulative_essential']/1e18:.4f} | {last['cumulative_all_samples']/1e18:.4f} |")
        lines += ["", "These phase costs stop at the last consecutive step with verified input data. Teacher phases, when available, stop at the selected frozen checkpoint. No full-pipeline total is claimed for unfinished runs.", ""]
        initial = ledger["compute"].get("shared_initial_distillation")
        if initial:
            lines += [f"Shared 0.6B → 1.7B initialization: **{initial['total_flops']/1e18:.4f} EFLOP** "
                      f"({initial['trace_generation_flops']/1e18:.4f} trace generation + "
                      f"{initial['student_training_flops']/1e18:.4f} off-policy training). "
                      "Replayed prompt/response token totals matched all 1,000 logged batches. "
                      "This common cost is listed once, separately from the six new training phases.", ""]
        if compute_plot:
            lines += [f"![Compute comparison]({compute_plot.name})", "",
                      "Top row: each model's training phase only. Bottom row: cumulative cost including the common initialization for each new model, plus the full frozen-teacher RL cost for each OPD model. Teacher cost is not amortized across students; pretraining cost is outside this comparison. Original-base RL and OPD start without the extra initial distillation. Historical OPD references appear only when their identity, recipe and compute have been verified.", "",
                      "Latest validation with matching, consecutive compute coverage. Final sampled pass@k results are reported separately above:", "",
                      "| Model | Difficulty | Step | Validation (%) | Phase essential EFLOP | Pipeline essential EFLOP |",
                      "|---|---|---:|---:|---:|---:|"]
            for run in ledger["compute_comparison"]:
                if not run["points"]:
                    continue
                point = run["points"][-1]
                total = point["pipeline_essential_flops"]
                total_text = f"{total/1e18:.4f}" if total is not None else "Pending"
                lines.append(f"| {LABELS[run['arm']]} | {run['band']} | {point['step']} | "
                             f"{point['accuracy_pct']:.2f} | {point['phase_essential_flops']/1e18:.4f} | {total_text} |")
            lines += ["", "Curves use exact checkpoint steps, without interpolating missing compute. Both essential and all-sample costs are retained in the JSON ledger. Check each phase's observation time and omitted validation steps there when the compute collector trails training.", ""]
    lines += [
              "Report the shared initial off-policy distillation cost, original teacher RL cost, and student RL/OPD cost separately. Equal steps do not imply equal samples, optimizer updates, or compute. Performance recovery does not establish that initial distillation erased pretraining knowledge. These are single-seed experiments; validation selects the best checkpoint.", ""]
    if ledger["observation_errors"]:
        lines += ["## Observation errors", "", "Cached observations may be older for the runs below; these are not proof of training failure.", ""]
        lines += [f"- {e['run']} ({e['stage']}): {e['error']}" for e in ledger["observation_errors"]]
    output.with_suffix(".md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "rl-distill-scripts/figures/qwen3_distilled_1p7b_rl_vs_opd")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    cache_path = GRID / "report_cache.json"
    cache = refresh(plan, cache_path) if args.refresh else json.loads(cache_path.read_text())
    ledger = build_ledger(plan, cache, json.loads((GRID / "latest_status.json").read_text()),
                          json.loads((GRID / "reference_validation.json").read_text()))
    compute_path = GRID / "flops_ledger.json"
    if compute_path.exists():
        ledger["compute"] = json.loads(compute_path.read_text())
        ledger["flops_status"] = "Partial phase-by-phase FLOP ledger available. Shared initial distillation and complete end-to-end comparison remain pending."
        initial_path = GRID / "initial_flops.json"
        if initial_path.exists():
            initial = json.loads(initial_path.read_text())
            if initial["verified_training_steps"] != 1000 or initial["student_config_sha256"] != ledger["compute"]["model_sha256"]:
                raise ValueError("shared-initialization ledger identity/coverage mismatch")
            ledger["compute"]["shared_initial_distillation"] = initial
            ledger["flops_status"] = "Shared initialization is verified. Each phase's counted-through step below states the extent of its compute coverage; training-job states and audited final evaluations are listed above."
        ledger["observation_errors"] += [{**error, "stage": "compute"} for error in ledger["compute"].get("observation_errors", [])]
    ledger["compute_comparison"] = compute_comparison(ledger)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output.with_suffix(".json"), ledger)
    render(ledger, args.output)
    print(args.output.with_suffix(".md"))
    print(json.dumps({"curves": sum(r["validation"] is not None for r in ledger["runs"]),
                      "evaluations": len(ledger["evaluations"]), "observation_errors": ledger["observation_errors"]}))


if __name__ == "__main__":
    main()
