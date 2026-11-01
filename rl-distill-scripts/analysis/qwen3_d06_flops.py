#!/usr/bin/env python3
"""Essential-FLOP ledger for the distilled-1.7B study; no job mutations.

Preserve the earlier plot's user-selected arithmetic convention, including the
idealized mixed-correctness-only RL training count. Also expose full-batch
training FLOPs. Neither variant is a hardware-counter measurement.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from qwen3_distilled_1p7b_report import GRID, PLAN, ROOT, SCALARS, VAL, now, write_json

TOKENIZER_MODEL = "Qwen/Qwen3-1.7B-Base"
TOKENIZER_REVISION = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
CACHE = GRID / "flops_cache.json"
METHOD = "d06_essential_flops_v1"


def load_model_config():
    path = GRID / "flops_model_config.json"
    if not path.exists():
        import boto3
        source = json.loads(PLAN.read_text())["runs"][0]["student_init_s3_uri"] + "/config.json"
        bucket, key = source[5:].split("/", 1)
        raw = boto3.Session(profile_name="ml-worker").client("s3").get_object(Bucket=bucket, Key=key)["Body"].read()
        write_json(path, {"source": source, "sha256": hashlib.sha256(raw).hexdigest(), "config": json.loads(raw)})
    return json.loads(path.read_text())


def logged_tables(history):
    """Use W&B's step-specific immutable table pointer, not file-list order."""
    result = {}
    for row in history:
        value = row.get("train/generations")
        if value is None:
            continue
        step = row["_step"]
        if (type(step) is not int or step < 1 or not isinstance(value, dict)
                or not str(value.get("path", "")).startswith("media/table/train/generations_")
                or len(value.get("sha256", "")) != 64):
            raise ValueError("invalid logged training-table identity")
        entry = {"file": value["path"], "sha256": value["sha256"]}
        if str(step) in result and result[str(step)] != entry:
            raise ValueError(f"conflicting logged training-table references at step {step}")
        result[str(step)] = entry
    return result


def model_constants(config):
    h, layers, width = (config[k] for k in ("hidden_size", "num_hidden_layers", "intermediate_size"))
    q, kv, d = (config[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    block = layers * (2 * h * q * d + 2 * h * kv * d + 3 * h * width)
    return {"block_matmul_parameters": block, "response_matmul_parameters": block + h * config["vocab_size"],
            "attention_width": layers * q * d}


def forward(model, prompt, response):
    return (2 * model["block_matmul_parameters"] * prompt
            + 2 * model["response_matmul_parameters"] * response
            + 2 * model["attention_width"] * (prompt + response) ** 2)


def step_cost(arm, model, row, lengths):
    p, r = np.array(lengths["prompt"], dtype=float), np.array(lengths["response"], dtype=float)
    scores = np.array(lengths["score"], dtype=float)
    if len(p) == 0 or p.shape != r.shape or p.shape != scores.shape or np.any(p <= 0) or np.any(r < 0) or r.mean() <= 0:
        raise ValueError("invalid trace lengths")
    if not all(np.all(np.isfinite(x)) for x in (p, r, scores)):
        raise ValueError("nonfinite trace data")
    # Correctness follows the earlier ledger: undo DAPO's soft overlength penalty
    # using retokenized response length, before rescaling to the batch mean.
    penalty = -np.clip((r - 6144) / 2048, 0, 1) if arm == "rl" else 0
    correct = scores - penalty > 0.5
    p *= row["prompt_length/mean"] / p.mean()
    r *= row["response_length/mean"] / r.mean()
    total = row["train/num_responses_all_generated"]
    if total != (1024 if arm == "rl" else 128):
        raise ValueError("unexpected sample count for this ledger's fixed recipe")
    cost = forward(model, p, r)
    if arm == "opd":
        generated = float(total * cost.mean())
        return {"generation": generated, "teacher_scoring": generated, "training_essential": 3 * generated,
                "training_all_samples": 3 * generated, "fraction_counted_for_training": 1.0,
                "class_length_fallback": False, "response_tokens": float(total * r.mean())}
    if arm != "rl":
        raise ValueError("unknown training arm")
    counts = [row[f"train/reward_group/{kind}/count"] for kind in ("all_zero", "all_one", "mixed")]
    if any(c < 0 or c != int(c) for c in counts) or sum(counts) != 64:
        raise ValueError("inconsistent RL correctness-group counts")
    zero, one, mixed = (16 * c for c in counts)
    mixed_correct = row["train/acc_mean"] * total - one
    mixed_wrong = mixed - mixed_correct
    if min(mixed_correct, mixed_wrong) < -1e-6:
        raise ValueError("inconsistent mixed-group correctness")
    fallback = False

    def class_mean(mask):
        nonlocal fallback
        if not mask.any():
            fallback = True
            return cost.mean()
        return cost[mask].mean()

    trained = 3 * (mixed_correct * class_mean(correct) + mixed_wrong * class_mean(~correct))
    prefill = 2 * model["block_matmul_parameters"] * p + 2 * model["attention_width"] * p**2
    decode = 2 * model["response_matmul_parameters"] * r + 2 * model["attention_width"] * ((p + r)**2 - p**2)
    generated = 64 * prefill.mean() + total * decode.mean()
    return {"generation": float(generated), "teacher_scoring": 0.0, "training_essential": float(trained),
            "training_all_samples": float(3 * total * cost.mean()), "fraction_counted_for_training": float(mixed / total),
            "class_length_fallback": fallback, "response_tokens": float(total * r.mean())}


def accumulate(arm, model, history, tables, limit=None):
    """Only count a contiguous prefix with both scalar observations and same-step traces."""
    rows = {r["_step"]: r for r in history}
    latest = max((s for s, r in rows.items() if r.get("actor/grad_norm") is not None), default=0)
    if limit is not None:
        latest = min(latest, limit)
    result, missing = [], []
    essential = all_samples = tokens = 0.0
    for step in range(1, latest + 1):
        if step not in rows or str(step) not in tables:
            missing.append(step)
            break
        try:
            costs = step_cost(arm, model, rows[step], tables[str(step)])
        except KeyError:
            missing.append(step)
            break
        essential += costs["generation"] + costs["teacher_scoring"] + costs["training_essential"]
        all_samples += costs["generation"] + costs["teacher_scoring"] + costs["training_all_samples"]
        tokens += costs["response_tokens"]
        result.append({"step": step, **costs, "cumulative_essential": essential,
                       "cumulative_all_samples": all_samples, "cumulative_response_tokens": tokens})
    return {"observed_training_step": latest, "counted_through_step": len(result),
            "first_missing_steps": missing, "steps": result}


def run_specs(plan):
    specs = [{"id": r["id"], "arm": r["arm"], "band": r["difficulty"],
              "wandb_path": f"egarcial-cmu/DAPO/{r['wandb_run_id']}", "limit": None} for r in plan["runs"]]
    for band, step in (("easy", 470), ("medium", 680), ("hard", 910)):
        specs.append({"id": f"teacher-{band}", "arm": "rl", "band": band,
                      "wandb_path": f"rl-distill/DAPO/q3-1.7b-{band}-es5-s42-v1", "limit": step})
        teacher_uri = next(r["teacher_s3_uri"] for r in plan["runs"] if r["id"] == f"opd-{band}")
        specs.append({"id": f"original-opd-{band}", "arm": "opd", "band": band, "limit": None,
                      "teacher_s3_uri": teacher_uri,
                      "wandb_path": f"rl-distill/DAPO/q3-opd-q1p7b{band[0]}-s{step}-to-q1p7b-base-pgk1-base-v1-s42"})
    return specs


def verify_original_opd(config, teacher_uri):
    """Check historical OPD's student, teacher, objective and batch before reuse."""
    actor = config["actor_rollout_ref"]
    distill = config["distillation"]
    loss = distill["distillation_loss"]
    expected_teacher = "/tmp/onpolicy_teacher/s3_" + hashlib.md5(teacher_uri.encode()).hexdigest()[:12]
    student = actor["model"]["path"]
    if ("models--Qwen--Qwen3-1.7B-Base/snapshots/" + TOKENIZER_REVISION not in student
            or distill["teacher_model"]["model_path"] != expected_teacher
            or config["data"]["train_batch_size"] != 128 or actor["rollout"]["n"] != 1
            or actor["actor"]["ppo_mini_batch_size"] != 128
            or loss["loss_mode"] != "k1" or loss["use_policy_gradient"] is not True
            or loss["use_task_rewards"] is not False):
        raise ValueError("historical OPD identity/recipe mismatch")
    return {"student_path": student, "teacher_s3_uri": teacher_uri,
            "teacher_local_path": expected_teacher, "batch_prompts": 128, "responses_per_prompt": 1,
            "loss_mode": "pg-k1", "use_task_rewards": False}


def refresh(specs, selected, raw_root):
    import boto3
    import wandb
    from dotenv import load_dotenv
    from tokenizers import Tokenizer

    load_dotenv(ROOT / ".env")
    if str(raw_root.resolve()).startswith("/mnt/efs/"):
        raise ValueError("raw trace-table cache must be on local storage, not EFS")
    api = wandb.Api(timeout=60)
    # Read the actual initialization's tokenizer directly. Avoid importing the
    # model/torch stack just to count tokens in a CPU analysis process.
    source = json.loads(PLAN.read_text())["runs"][0]["student_init_s3_uri"] + "/tokenizer.json"
    bucket, key = source[5:].split("/", 1)
    raw_tokenizer = boto3.Session(profile_name="ml-worker").client("s3").get_object(Bucket=bucket, Key=key)["Body"].read()
    tokenizer = Tokenizer.from_str(raw_tokenizer.decode())
    tokenizer.no_padding()
    tokenizer.no_truncation()
    tokenizer_identity = {"model": TOKENIZER_MODEL, "revision": TOKENIZER_REVISION,
                          "source": source, "sha256": hashlib.sha256(raw_tokenizer).hexdigest()}
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {"runs": {}}
    previous_hash = cache.get("tokenizer", {}).get("sha256")
    if previous_hash and previous_hash != tokenizer_identity["sha256"]:
        raise ValueError("tokenizer changed; refusing to mix trace-length caches")
    errors = []
    for spec in specs:
        if selected and spec["id"] not in selected:
            continue
        prior = cache["runs"].get(spec["id"], {})
        try:
            remote = api.run(spec["wandb_path"])
            recipe = verify_original_opd(remote.config, spec["teacher_s3_uri"]) if spec["id"].startswith("original-opd-") else None
            rows = {}
            for key in SCALARS:
                for item in remote.history(keys=[key], samples=100000, pandas=False):
                    if item.get(key) is not None:
                        step = int(item["_step"])
                        rows.setdefault(step, {"_step": step})[key] = float(item[key])
            references = logged_tables(remote.history(keys=["train/generations"], samples=100000, pandas=False))
            references = {s: r for s, r in references.items() if spec["limit"] is None or int(s) <= spec["limit"]}
            by_path = {r["file"]: (int(s), r["sha256"]) for s, r in references.items()}
            tables = {s: t for s, t in prior.get("tables", {}).items()
                      if s in references and all(t[k] == references[s][k] for k in ("file", "sha256"))}
            names = {t["file"] for t in tables.values()}
            for file in remote.files(per_page=1000):
                if file.name not in by_path or file.name in names:
                    continue
                target = raw_root / spec["id"]
                file.download(root=str(target), replace=False, exist_ok=True)
                raw = (target / file.name).read_bytes()
                expected_step, expected_sha = by_path[file.name]
                if hashlib.sha256(raw).hexdigest() != expected_sha:
                    raise ValueError("trace-table content differs from the logged SHA256")
                table = json.loads(raw)
                columns = table["columns"]
                idx = {k: columns.index(k) for k in ("step", "input", "output", "score")}
                steps = {r[idx["step"]] for r in table["data"]}
                if len(steps) != 1:
                    raise ValueError("trace table mixes training steps")
                step = steps.pop()
                if step != expected_step:
                    raise ValueError("trace-table step differs from its history reference")
                lengths = {key: [len(encoded.ids) for encoded in tokenizer.encode_batch([r[idx[column]] for r in table["data"]],
                            add_special_tokens=False)] for key, column in (("prompt", "input"), ("response", "output"))}
                lengths.update(score=[float(r[idx["score"]]) for r in table["data"]], file=file.name,
                               sha256=hashlib.sha256(raw).hexdigest())
                if str(step) in tables:
                    old = tables[str(step)]
                    if any(old[k] != lengths[k] for k in ("prompt", "response", "score")):
                        raise ValueError(f"ambiguous trace tables at step {step}")
                tables[str(step)] = lengths
            cache["runs"][spec["id"]] = {**spec, "observed_at": now(), "history": [rows[s] for s in sorted(rows)],
                                         "table_references": references, "tables": tables, "verified_recipe": recipe}
            print(json.dumps({"run": spec["id"], "history_rows": len(rows), "trace_steps": len(tables)}), flush=True)
        except Exception as error:
            errors.append({"run": spec["id"], "error": f"{type(error).__name__}: {error}"})
            print(json.dumps(errors[-1]), flush=True)
        cache.update(observed_at=now(), observation_errors=errors, tokenizer=tokenizer_identity)
        write_json(CACHE, cache)
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--runs", nargs="*")
    parser.add_argument("--raw-cache", type=Path, default=Path("/tmp/qwen3_d06_flops"))
    args = parser.parse_args()
    specs = run_specs(json.loads(PLAN.read_text()))
    cache = refresh(specs, args.runs, args.raw_cache) if args.refresh else json.loads(CACHE.read_text())
    model = load_model_config()
    consts = model_constants(model["config"])
    ledger = {"method": METHOD, "generated_at": now(), "model_source": model["source"], "model_sha256": model["sha256"],
              "model_constants": consts, "tokenizer": cache["tokenizer"], "runs": {},
              "observation_errors": cache.get("observation_errors", []),
              "shared_initial_distillation": None,
              "notes": ["Algorithmic estimates, not GPU hardware counters.",
                        "Essential RL training counts only mixed-correctness groups; all-sample count is also shown.",
                        "Excludes validation, padding, checkpoint recompute, old-logprob recompute, and prompt-position LM head.",
                        "Same-step sampled trace lengths are rescaled to exact logged batch means; quadratic attention is estimated.",
                        "Shared initialization is reported separately; no full-pipeline total is claimed for unfinished runs."]}
    initial_path = GRID / "initial_flops.json"
    if initial_path.exists():
        initial = json.loads(initial_path.read_text())
        if initial["verified_training_steps"] != 1000 or initial["student_config_sha256"] != model["sha256"]:
            raise ValueError("shared-initialization ledger identity/coverage mismatch")
        ledger["shared_initial_distillation"] = initial
    for spec in specs:
        if spec["id"] in cache["runs"]:
            run = cache["runs"][spec["id"]]
            ledger["runs"][spec["id"]] = {**spec, "observed_at": run["observed_at"],
                "verified_recipe": run.get("verified_recipe"),
                **accumulate(spec["arm"], consts, run["history"], run["tables"], spec["limit"])}
    write_json(GRID / "flops_ledger.json", ledger)
    for name, run in ledger["runs"].items():
        last = run["steps"][-1] if run["steps"] else {}
        print(json.dumps({"run": name, "through_step": run["counted_through_step"],
                          "essential_eflop": last.get("cumulative_essential", 0) / 1e18,
                          "all_samples_eflop": last.get("cumulative_all_samples", 0) / 1e18,
                          "first_missing_steps": run["first_missing_steps"]}))


if __name__ == "__main__":
    main()
