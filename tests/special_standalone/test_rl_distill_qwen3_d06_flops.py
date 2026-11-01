"""Arithmetic checks and incomplete-history boundaries for the D06 FLOP ledger."""
import importlib.util
from pathlib import Path
import sys

import pytest

ANALYSIS = Path(__file__).resolve().parents[2] / "rl-distill-scripts/analysis"
sys.path.insert(0, str(ANALYSIS))
spec = importlib.util.spec_from_file_location("d06_flops", ANALYSIS / "qwen3_d06_flops.py")
flops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flops)


def toy_model():
    # 30 block matmul parameters, 10 output-head parameters, attention width 2.
    return flops.model_constants({"hidden_size": 2, "num_hidden_layers": 1, "intermediate_size": 3,
                                  "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 1, "vocab_size": 5})


def row(*, step=1, mixed=64, arm="rl"):
    return {"_step": step, "actor/grad_norm": 1, "prompt_length/mean": 2, "response_length/mean": 3,
            "train/num_responses_all_generated": 1024 if arm == "rl" else 128,
            "train/reward_group/all_zero/count": 64-mixed, "train/reward_group/all_one/count": 0,
            "train/reward_group/mixed/count": mixed, "train/acc_mean": mixed / 128}


LENGTHS = {"prompt": [2, 2], "response": [3, 3], "score": [0, 1]}


def test_forward_and_opd_include_student_generation_teacher_and_backward():
    # Forward: 120 prompt + 240 response + 100 causal attention = 460 FLOPs.
    assert flops.forward(toy_model(), 2, 3) == 460
    out = flops.step_cost("opd", toy_model(), row(arm="opd"), LENGTHS)
    assert out["generation"] == 58880
    assert out["teacher_scoring"] == 58880
    assert out["training_essential"] == 176640


def test_rl_shares_prompt_prefill_and_exposes_zero_group_convention():
    mixed = flops.step_cost("rl", toy_model(), row(), LENGTHS)
    zero = flops.step_cost("rl", toy_model(), row(mixed=0), LENGTHS)
    # Prefill: 64*136; decode: 1024*324. Generation is charged even for zero-advantage groups.
    assert mixed["generation"] == zero["generation"] == 340480
    assert mixed["training_essential"] == mixed["training_all_samples"] == 1413120
    assert zero["training_essential"] == 0
    assert zero["training_all_samples"] == 1413120


def test_only_contiguous_evidenced_steps_contribute_to_compute():
    history = [row(step=s, arm="opd") for s in (1, 2, 3)]
    ledger = flops.accumulate("opd", toy_model(), history, {"1": LENGTHS, "3": LENGTHS})
    assert ledger["counted_through_step"] == 1
    assert ledger["first_missing_steps"] == [2]
    assert ledger["steps"][0]["cumulative_essential"] == 294400


def test_teacher_compute_stops_at_selected_checkpoint():
    history = [row(step=s, arm="opd") for s in (1, 2, 3)]
    tables = {str(s): LENGTHS for s in (1, 2, 3)}
    ledger = flops.accumulate("opd", toy_model(), history, tables, limit=2)
    assert ledger["counted_through_step"] == 2
    assert ledger["steps"][-1]["cumulative_essential"] == 588800


@pytest.mark.parametrize("change", [{"train/num_responses_all_generated": 512},
                                   {"train/reward_group/mixed/count": 65}])
def test_recipe_or_group_count_mismatch_fails(change):
    bad = row()
    bad.update(change)
    with pytest.raises(ValueError):
        flops.step_cost("rl", toy_model(), bad, LENGTHS)


def test_resumed_run_uses_logged_table_identity_not_ambiguous_file_list():
    chosen = {"path": "media/table/train/generations_128_original.table.json", "sha256": "a"*64}
    refs = flops.logged_tables([{"_step": 129, "train/generations": chosen}])
    assert refs["129"] == {"file": chosen["path"], "sha256": "a"*64}
    # A replayed table can exist among run files without being the table logged at this step.
    assert refs["129"]["file"] != "media/table/train/generations_129_replayed.table.json"
    with pytest.raises(ValueError, match="conflicting"):
        flops.logged_tables([{"_step": 129, "train/generations": chosen},
                             {"_step": 129, "train/generations": {**chosen, "sha256": "b"*64}}])


def test_historical_opd_reuse_requires_same_teacher_student_and_pg_recipe():
    import copy
    import hashlib
    uri = "s3://bucket/original-base-rl/global_step_470/actor/huggingface"
    config = {"data": {"train_batch_size": 128},
              "actor_rollout_ref": {"actor": {"ppo_mini_batch_size": 128}, "rollout": {"n": 1},
                  "model": {"path": "/cache/models--Qwen--Qwen3-1.7B-Base/snapshots/" + flops.TOKENIZER_REVISION}},
              "distillation": {"teacher_model": {"model_path": "/tmp/onpolicy_teacher/s3_" + hashlib.md5(uri.encode()).hexdigest()[:12]},
                  "distillation_loss": {"loss_mode": "k1", "use_policy_gradient": True, "use_task_rewards": False}}}
    assert flops.verify_original_opd(config, uri)["teacher_s3_uri"] == uri
    with pytest.raises(ValueError, match="identity/recipe"):
        flops.verify_original_opd(config, uri.replace("470", "460"))
    for key, value in (("use_policy_gradient", False), ("use_task_rewards", True), ("loss_mode", "k3")):
        changed = copy.deepcopy(config)
        changed["distillation"]["distillation_loss"][key] = value
        with pytest.raises(ValueError, match="identity/recipe"):
            flops.verify_original_opd(changed, uri)
