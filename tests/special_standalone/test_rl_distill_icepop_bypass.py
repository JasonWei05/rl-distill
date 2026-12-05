"""IcePop RL without an old-policy pass (INTELLECT-3 arXiv:2512.16144 Sec. 3.3; arXiv:2607.07508 Sec. 3.1).

Loss = -token_mean( sg(M(r_t)) * A_t * log pi_theta(y_t) ),  r_t = pi_theta / pi_vLLM from the training forward pass,
M(r) = r inside [0.5, 5.0] else 0; a rollout with any token ratio < 1e-5 is dropped (seq_max_k2 > 0.5*ln(1e5)^2).
"""
import math
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from verl.trainer.ppo.core_algos import get_policy_loss_fn

VETO_K2 = 0.5 * math.log(1e5) ** 2  # 66.27...


def make_config(rs=None, rs_threshold=None):
    corr = {"loss_type": "reinforce", "rollout_is": "token", "rollout_is_threshold": "0.5_5.0",
            "rollout_is_batch_normalize": False, "rollout_rs": rs, "rollout_rs_threshold": rs_threshold, "bypass_mode": True}
    return SimpleNamespace(policy_loss=OmegaConf.create({"loss_mode": "bypass_mode", "rollout_correction": corr}),
                           global_batch_info={}, loss_scale_factor=None)


def run(log_prob, rollout_log_prob, adv, mask, config):
    lp = log_prob.clone().requires_grad_(True)
    loss, metrics = get_policy_loss_fn("bypass_mode")(old_log_prob=rollout_log_prob, log_prob=lp, advantages=adv,
                                                      response_mask=mask, loss_agg_mode="token-mean", config=config)
    loss.backward()
    return loss.detach(), lp.grad, metrics


def test_loss_matches_paper_formula_and_band_masks_tokens():
    torch.manual_seed(0)
    mask = torch.ones(2, 6)
    rollout_lp = -torch.rand(2, 6) * 3
    # ratios: in band, below 0.5, above 5, near 1
    log_ratio = torch.tensor([[0.0, math.log(0.4), math.log(6.0), 0.1, -0.2, math.log(4.9)],
                              [math.log(0.51), 0.05, -0.05, math.log(0.49), 0.3, 0.0]])
    lp = rollout_lp + log_ratio
    adv = torch.randn(2, 6)
    loss, grad, _ = run(lp, rollout_lp, adv, mask, make_config())
    r = log_ratio.exp()
    w = torch.where((r >= 0.5) & (r <= 5.0), r, torch.zeros_like(r))
    n = mask.sum()
    expected = (-(w * adv * lp) * mask).sum() / n
    assert torch.allclose(loss, expected, atol=1e-6)
    # gradient is the IS-weighted REINFORCE gradient; w is a constant (stop-gradient)
    assert torch.allclose(grad, -(w * adv * mask) / n, atol=1e-6)
    assert grad[0, 1] == 0 and grad[0, 2] == 0 and grad[1, 3] == 0  # outside [0.5, 5] -> no gradient
    assert grad[0, 5] != 0 and grad[1, 0] != 0  # just inside the band keeps its gradient


def test_no_old_policy_needed_ratio_one_is_plain_reinforce():
    mask = torch.ones(1, 4)
    lp = -torch.rand(1, 4)
    adv = torch.tensor([[1.0, -1.0, 0.5, 2.0]])
    _, grad, _ = run(lp, lp.clone(), adv, mask, make_config())  # pi_theta == pi_vLLM
    assert torch.allclose(grad, -adv / 4)


def test_rollout_veto_drops_sequence_with_tiny_ratio():
    mask = torch.ones(2, 4)
    rollout_lp = torch.full((2, 4), -1.0)
    log_ratio = torch.zeros(2, 4)
    log_ratio[0, 2] = math.log(1e-6)  # one token far below 1e-5 -> whole rollout 0 dropped
    lp = rollout_lp + log_ratio
    adv = torch.ones(2, 4)
    _, grad, _ = run(lp, rollout_lp, adv, mask, make_config("seq_max_k2", VETO_K2))
    assert torch.count_nonzero(grad[0]) == 0
    assert torch.count_nonzero(grad[1]) == 4
    # a ratio of 1e-4 (above the veto) keeps the rollout; only the out-of-band token loses its weight
    log_ratio[0, 2] = math.log(1e-4)
    _, grad, _ = run(rollout_lp + log_ratio, rollout_lp, adv, mask, make_config("seq_max_k2", VETO_K2))
    assert torch.count_nonzero(grad[0]) == 3


def test_dapo_trainer_bypass_skips_old_log_prob_pass():
    pytest.importorskip("ray")
    from verl import DataProto
    from dapo_ray_trainer import RayDAPOTrainer

    trainer = object.__new__(RayDAPOTrainer)
    trainer.config = OmegaConf.create({
        "algorithm": {"rollout_correction": {"bypass_mode": True, "loss_type": "reinforce", "rollout_is": "token",
                                             "rollout_is_threshold": "0.5_5.0"}},
        "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": "bypass_mode"}}}})
    trainer.use_reference_policy = False

    def boom(*a, **k):
        raise AssertionError("old log-prob pass must be skipped in bypass mode")
    trainer._compute_old_log_prob = boom
    responses = torch.ones(2, 3, dtype=torch.long)
    batch = DataProto.from_dict({"responses": responses, "attention_mask": torch.ones(2, 5, dtype=torch.long),
                                 "rollout_log_probs": -torch.rand(2, 3)})
    out = trainer.compute_kl_related_metrics(batch, {}, {})
    assert torch.equal(out.batch["old_log_probs"], out.batch["rollout_log_probs"])

    trainer.config.actor_rollout_ref.actor.policy_loss.loss_mode = "vanilla"  # misconfigured workers -> refuse
    with pytest.raises(ValueError):
        trainer.compute_kl_related_metrics(batch, {}, {})


# ---- OPD aligned with RL: same bypass loss, only the advantage (-clip(k1)) and the band ([0.5, 2]) differ ----

def _opd_inputs(seed=0):
    torch.manual_seed(seed)
    bsz, n = 3, 7
    mask = torch.ones(bsz, n); mask[2, 5:] = 0
    rollout_lp = -torch.rand(bsz, n) * 2                       # pi_vLLM
    log_ratio = torch.randn(bsz, n) * 0.6                       # spans inside and outside [0.5, 2]
    train_lp = rollout_lp + log_ratio                           # pi_train (training forward pass)
    teacher_lp = train_lp - torch.randn(bsz, n) * 0.4 - 0.1     # pi_teacher
    return mask, rollout_lp, train_lp, teacher_lp


def _opd_loss(monkeypatch, mode, mask, rollout_lp, train_lp, teacher_lp):
    from tensordict import TensorDict
    import verl.trainer.distillation.losses as L
    from verl.workers.config.distillation import DistillationLossConfig
    monkeypatch.setattr(L, "no_padding_2_padding", lambda t, d: t)
    lcfg = DistillationLossConfig(loss_mode="k1", topk=1, use_task_rewards=False, use_policy_gradient=True,
                                  policy_loss_mode="vanilla", loss_max_clamp=5.0, log_prob_min_clamp=None)
    gbi = {"dp_size": 1, "batch_num_tokens": int(mask.sum()), "global_batch_size": mask.shape[0], "loss_scale_factor": None}
    if mode == "legacy":   # today's OPD: old pass == training pass; driver IcePop weights from pi_old/pi_vLLM, band [0.5, 2]
        r = (train_lp - rollout_lp).exp()
        w = torch.where((r >= 0.5) & (r <= 2.0), r, torch.zeros_like(r)) * mask
        data = {"old_log_probs": train_lp.clone(), "rollout_is_weights": w}
        policy_loss = OmegaConf.create({"loss_mode": "vanilla"})
    else:                  # aligned: no old pass; old_log_probs = vLLM; actor bypass loss with the OPD band
        data = {"old_log_probs": rollout_lp.clone()}
        policy_loss = OmegaConf.create({"loss_mode": "bypass_mode", "rollout_correction": {
            "loss_type": "reinforce", "rollout_is": "token", "rollout_is_threshold": "0.5_2.0",
            "rollout_is_batch_normalize": False, "rollout_rs": None, "rollout_rs_threshold": None, "bypass_mode": True}})
    td = TensorDict({"response_mask": mask, "teacher_logprobs": teacher_lp.unsqueeze(-1), **data}, batch_size=[mask.shape[0]])
    config = SimpleNamespace(policy_loss=policy_loss, global_batch_info=dict(gbi), loss_scale_factor=None, loss_agg_mode="token-mean")
    lp = train_lp.clone().requires_grad_(True)
    loss, metrics = L.distillation_loss(config, SimpleNamespace(distillation_loss=lcfg), {"log_probs": lp}, td)
    loss.backward()
    return loss.detach(), lp.grad, metrics


def test_aligned_opd_gradient_equals_current_opd(monkeypatch):
    inputs = _opd_inputs()
    _, g_legacy, _ = _opd_loss(monkeypatch, "legacy", *inputs)
    _, g_aligned, metrics = _opd_loss(monkeypatch, "aligned", *inputs)
    assert torch.count_nonzero(g_aligned) > 0
    assert torch.allclose(g_legacy, g_aligned, atol=1e-6)
    assert not any(k.startswith("distillation/_") for k in metrics)  # metric names keep their prefix


def test_aligned_opd_is_rl_bypass_loss_with_distillation_advantage(monkeypatch):
    mask, rollout_lp, train_lp, teacher_lp = _opd_inputs(1)
    loss, grad, _ = _opd_loss(monkeypatch, "aligned", mask, rollout_lp, train_lp, teacher_lp)
    adv = -(train_lp - teacher_lp).clamp(-5.0, 5.0)              # A = -clip(k1)
    cfg = make_config(); cfg.policy_loss.rollout_correction.rollout_is_threshold = "0.5_2.0"
    cfg.global_batch_info = {"dp_size": 1, "batch_num_tokens": int(mask.sum()), "global_batch_size": mask.shape[0], "loss_scale_factor": None}
    rl_loss, rl_grad, _ = run(train_lp, rollout_lp, adv, mask, cfg)  # the RL objective, same function
    assert torch.allclose(loss, rl_loss, atol=1e-6) and torch.allclose(grad, rl_grad, atol=1e-6)
