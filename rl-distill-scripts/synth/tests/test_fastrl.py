"""fastrl.py on a synth task: training, resume, outputs, the loss against a plain-Python reference of the math recipe's,
the update's invariance to micro-batches and GPUs."""

import argparse
import json
import math
import os
import shutil
import sys

import pytest
import torch

import fastrl
from conftest import gpus
from data import Dataset
from model import half, hf_config, init_weights, load_model, response_mask, save_model


@pytest.fixture(scope="module")
def base(sudoku_data, tmp_path_factory):
    d = Dataset(sudoku_data)
    hf = hf_config("2XS", len(d.task.WORDS), d.width)
    path = str(tmp_path_factory.mktemp("base") / "p1")
    save_model(path, init_weights(hf, 0), hf, {"config": d.cfg, "size": "2XS", "seed": 0, "level": "p1"})
    return path


def args(base, data, out, steps, minibatches=1):
    """fastrl.py's arguments of a 4-prompt run, every other flag at its default."""
    return fastrl.parser().parse_args([
        "--base", base, "--data", data, "--out", str(out), "--batch", "4", "--seed", "3", "--steps", str(steps),
        "--minibatches", str(minibatches), "--wandb-project", "x", "--wandb-id", "t"])


@pytest.fixture(scope="module")
def teacher(base, tmp_path_factory):
    """The base with its (tied) embedding x 3: a peaked distribution far from the base's."""
    hf, synth, w = load_model(base)
    head = "lm_head.weight" if "lm_head.weight" in w else "model.embed_tokens.weight"
    path = str(tmp_path_factory.mktemp("teacher") / "t")
    save_model(path, {**w, head: 3 * w[head]}, hf, synth)
    return path


@gpus(1)
def test_teacher_logprobs_are_the_sampled_tokens(base, sudoku_data, tmp_path):
    """--teacher the base itself: its log-probs of the sampled tokens, in micro-batches of one prompt, are the sampler's
    up to fp16 rounding (k1 ~ 0)."""
    tr = fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path, 0)), "teacher": base, "micro": 1}))
    prompts = torch.from_numpy(tr.train[:4]).cuda().long()
    torch.manual_seed(0)
    tok, logp, _ = tr.decoder.generate(half(tr.params), prompts, tr.n)
    mask = response_mask(tok)
    t = tr.teacher_logprobs(prompts, tok, mask)
    diff = (logp - t).abs()[mask]
    assert diff.mean() < 4e-3 and diff.max() < 0.5


@gpus(1)
def test_opd_moves_the_student_to_the_teacher(base, teacher, sudoku_data, tmp_path):
    """--teacher: every trained token's advantage is -clip(k1, 5) and every group is trained; the sampled reverse-KL
    estimate (distill/k1) falls by half over 20 steps; the teacher's forward counts in the TFLOPs; resuming without it fails."""
    tr = fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path, 20)), "teacher": teacher, "lr": 1e-3,
                                              "patience": 1000}))
    tr.validate = lambda: {"val/score": 0.5}
    seen, update, step = [], tr.update, tr.train_step
    tr.update = lambda *x: (seen.append(x[3:5]), update(*x))[1]
    kl = []
    tr.train_step = lambda: (m := step(), kl.append(m["distill/k1"]))[0]
    tr.run()
    adv, mask = seen[0]
    assert (adv[~mask] == 0).all() and adv.abs().max() <= fastrl.K1_CLIP and (adv[mask] != 0).float().mean() > 0.9
    assert kl[0] > 1 and kl[-1] < 0.5 * kl[0], kl
    f = tr.flops
    assert f["teacher"] > 0 and f["update_skipped"] == 0 and math.isclose(f["total"], f["gen"] + f["update_actor"] + f["teacher"])
    with pytest.raises(AssertionError, match="same --minibatches / --lr / --n / --teacher"):
        fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path, 21)), "lr": 1e-3, "patience": 1000}))


@gpus(1)
def test_train_logprobs_full_holds_the_sampled_ones(base, sudoku_data, tmp_path):
    """full=True: the whole next-token distribution (normalized), whose sampled-token entries are the plain log-probs."""
    tr = fastrl.Trainer(args(base, sudoku_data, tmp_path, 0))
    prompts = torch.from_numpy(tr.train[:4]).cuda().long()
    tok, _, _ = tr.decoder.generate(half(tr.params), prompts, tr.n)
    w = half(tr.params)
    full = tr.model.train_logprobs(w, prompts, tok, tr.n, full=True)
    assert full.shape == (*tok.shape, tr.hf["vocab_size"]) and torch.allclose(full.exp().sum(-1), torch.ones(()).cuda(), atol=1e-4)
    assert torch.equal(full.gather(-1, tok[..., None]).squeeze(-1), tr.model.train_logprobs(w, prompts, tok, tr.n))


@pytest.mark.parametrize("forward", [False, True])
def test_kl_loss_is_the_exact_kl(forward):
    """kl_loss: sum_v pi (log pi - log pi_teacher) per token (forward: teacher and student swapped), masked and divided by
    `tokens`; its gradient is the KL's."""
    torch.manual_seed(0)
    s, t = torch.randn(3, 5, 7, requires_grad=True), torch.randn(3, 5, 7)
    mask = (torch.rand(3, 5) > 0.3).float()
    loss, st = fastrl.kl_loss(s.log_softmax(-1), t.log_softmax(-1), mask, 4.0, forward)
    student, teach = torch.distributions.Categorical(logits=s), torch.distributions.Categorical(logits=t)
    ref = torch.distributions.kl_divergence(*((teach, student) if forward else (student, teach)))
    ref = (ref * mask).sum() / 4.0
    assert torch.allclose(loss, ref) and st[0] == loss.detach() and (st[1:] == 0).all()
    g, = torch.autograd.grad(loss, s)
    assert torch.allclose(g, torch.autograd.grad(ref, s)[0], atol=1e-6)


@gpus(1)
def test_opd_rkl_moves_the_student_to_the_teacher(base, teacher, sudoku_data, tmp_path):
    """--distill-loss rkl: every group is trained, the exact reverse KL (distill/rkl) falls by half over 20 steps, the
    teacher's forward counts in the TFLOPs as with k1, and a k1 resume of an rkl run fails."""
    tr = fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path, 20)), "teacher": teacher, "lr": 1e-3,
                                              "patience": 1000, "distill_loss": "rkl"}))
    tr.validate = lambda: {"val/score": 0.5}
    kl, step = [], tr.train_step
    tr.train_step = lambda: (m := step(), kl.append(m["distill/rkl"]))[0]
    tr.run()
    assert kl[0] > 0.5 and kl[-1] < 0.5 * kl[0], kl
    f = tr.flops
    assert f["teacher"] > 0 and f["update_skipped"] == 0 and math.isclose(f["total"], f["gen"] + f["update_actor"] + f["teacher"])
    with pytest.raises(AssertionError, match="--distill-loss"):
        fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path, 21)), "teacher": teacher, "lr": 1e-3,
                                             "patience": 1000}))


@gpus(1)
def test_validation_logs_the_reverse_kl(base, teacher, sudoku_data, tmp_path):
    """With a teacher, validate() also returns val/rkl, the exact reverse KL on the validation samples: about 0 against the
    student itself, positive against another model; without one, no val/rkl."""
    make = lambda t: fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path, 1)), "teacher": t}))
    assert abs(make(base).validate()["val/rkl"]) < 1e-3
    v = make(teacher).validate()
    assert v["val/rkl"] > 1e-3 and "val/score" in v and not {"val/rkl_sum", "val/rkl_tokens"} & set(v), v
    assert "val/rkl" not in make(None).validate()


@gpus(1)
def test_off_policy_steps_sample_from_the_teacher(base, teacher, sudoku_data, tmp_path):
    """--off-policy-steps 10 --distill-loss rkl: steps 1-10 sample from the teacher's decoder and minimise the forward KL
    on them (it falls), 11-12 sample from the student's and minimise the reverse KL; --warmup-updates 2 ramps the lr at
    step 1 and again at step 11; a resume needs the same switch."""
    tr = fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path, 12)), "teacher": teacher, "lr": 1e-3,
                                              "patience": 1000, "distill_loss": "rkl", "off_policy_steps": 10, "warmup_updates": 2}))
    tr.validate = lambda: {"val/score": 0.5}
    sampled, kl, lrs, losses = [], [], [], []
    for name, d in (("teacher", tr.teacher_decoder), ("student", tr.decoder)):
        gen = d.generate
        d.generate = lambda *x, gen=gen, name=name, **k: (sampled.append(name), gen(*x, **k))[1]
    step, opt_step = tr.train_step, tr.scaler.step
    tr.train_step = lambda: (m := step(), kl.append(m.get("distill/fkl", m.get("distill/rkl"))), losses.append("distill/fkl" in m))[0]
    tr.scaler.step = lambda opt: (lrs.append(opt.param_groups[0]["lr"]), opt_step(opt))[1]
    tr.run()
    assert sampled == ["teacher"] * 10 + ["student"] * 2 and losses == [True] * 10 + [False] * 2
    assert [round(x / 1e-3, 6) for x in lrs] == [0.5] + [1.0] * 9 + [0.5, 1.0]
    assert kl[9] < 0.8 * kl[0], kl
    with pytest.raises(AssertionError, match="--off-policy-steps"):
        fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path, 13)), "teacher": teacher, "lr": 1e-3,
                                             "patience": 1000, "distill_loss": "rkl", "warmup_updates": 2}))


@gpus(1)
def test_train_and_resume(base, sudoku_data, tmp_path):
    """6 steps with validations at 2, 4, 6; the same run stopped at 2 and resumed to 6: same validation steps, same
    step-0 validation, weights restored exactly at the resume point. A run resumed right after its step-0 validation does
    not validate step 0 again."""
    fastrl.Trainer(args(base, sudoku_data, tmp_path / "a", 6)).run()
    fastrl.Trainer(args(base, sudoku_data, tmp_path / "b", 2)).run()
    saved = torch.load(tmp_path / "b" / "ckpt.pt")
    tr = fastrl.Trainer(args(base, sudoku_data, tmp_path / "b", 6))
    assert tr.step == 2 and all(torch.equal(tr.params[k].detach(), saved["params"][k]) for k in tr.params)
    assert tr.opt.state_dict()["state"][0]["step"] == 2
    tr.run()
    for run in ("a", "b"):
        best = json.load(open(tmp_path / run / "best.json"))
        done = json.load(open(tmp_path / run / "COMPLETE.json"))
        assert [h[0] for h in best["history"]] == [0, 2, 4, 6] and done["reason"] == "max_steps" and done["last_step"] == 6
        _, synth, _ = load_model(str(tmp_path / run / "best_hf"))
        assert synth["rl"]["step"] == best["best_step"] and synth["level"] == "p1"
    assert json.load(open(tmp_path / "a" / "best.json"))["history"][0] == json.load(open(tmp_path / "b" / "best.json"))["history"][0]
    fastrl.Trainer(args(base, sudoku_data, tmp_path / "c", 0)).run()
    fastrl.Trainer(args(base, sudoku_data, tmp_path / "c", 2)).run()
    assert [h[0] for h in json.load(open(tmp_path / "c" / "best.json"))["history"]] == [0, 2]


@gpus(1)
def test_fast_train_and_resume(base, sudoku_data, tmp_path):
    """--fast (the sampler's row layout and read kernel, micro-batches of sorted rows, ops' kernels): 4 steps, then
    resumed to 6; the sampler's admission estimate comes back from the checkpoint."""
    a = args(base, sudoku_data, tmp_path, 4)
    a.fast = True
    tr = fastrl.Trainer(a)
    tr.run()
    held = tr.decoder.held
    assert held and torch.load(tmp_path / "ckpt.pt")["held"] == [held] and tr.decoder.rows and tr.decoder.kernel and tr.model.fast
    a.steps = 6
    tr = fastrl.Trainer(a)
    assert tr.step == 4 and tr.decoder.held == held
    tr.run()
    assert [h[0] for h in json.load(open(tmp_path / "best.json"))["history"]] == [0, 2, 4, 6]


@gpus(1)
def test_minibatches_train_and_resume_guard(base, sudoku_data, tmp_path):
    """2 mini-batches of 2 prompts: two optimizer steps per training step; resuming with another --minibatches fails."""
    tr = fastrl.Trainer(args(base, sudoku_data, tmp_path, 2, minibatches=2))
    tr.run()
    assert tr.opt.state_dict()["state"][0]["step"] == 4
    with pytest.raises(AssertionError, match="same --minibatches"):
        fastrl.Trainer(args(base, sudoku_data, tmp_path, 4))


def test_one_minibatch_gradient_is_tis():
    """With pi_old = pi (one mini-batch) the clipped ratio is 1 and the gradient is -A min(pi / pi_rollout, cap) grad
    log pi summed over tokens / `tokens`; with pi_old != pi the clip binds (A > 0 above 1.28, A < 0 below 0.8)."""
    torch.manual_seed(0)
    B, R = 64, 30
    mask = (torch.arange(R) < torch.randint(1, R + 1, (B, 1))).float()
    logp = (-4 * torch.rand(B, R)).requires_grad_()
    rollout = (logp.detach() + 0.6 * torch.randn(B, R)) * mask
    adv = torch.randn(B, 1) * mask
    loss, st = fastrl.ppo_tis_loss(logp, logp.detach(), rollout, adv, mask, 123.0, 2.0)
    (g,) = torch.autograd.grad(loss, logp)
    ref = -adv * (logp.detach() - rollout).clamp(-20, 20).exp().clamp(max=2.0) * mask / 123.0
    torch.testing.assert_close(g, ref)
    assert st[1] == 0 and st[2] == 0 and 0.05 < st[4] * 123 / mask.sum() < 0.5
    old = logp.detach() + 0.5 * torch.randn(B, R)
    _, st = fastrl.ppo_tis_loss(logp, old, rollout, adv, mask, mask.sum(), 2.0)
    assert 0.05 < st[1] < 0.5 and st[2] != 0


def reference_token(lp, old, rollout, a, cap):
    """The math recipe's loss on one token in plain Python (docs/RECIPES.md 1.1) and its derivative in log pi:
    w = min(exp(clamp(old - rollout)), cap); rho = exp(clamp(lp - old));
    l = w max(-a rho, -a clip(rho, 0.8, 1.28)) for a >= 0, w min(-10 a, max(...)) for a < 0."""
    rho = math.exp(min(max(lp - old, -20.0), 20.0))
    w = min(math.exp(min(max(old - rollout, -20.0), 20.0)), cap)
    unclipped, clipped = -a * rho, -a * min(max(rho, 0.8), 1.28)
    l, d = (unclipped, -a * rho) if unclipped >= clipped else (clipped, 0.0)  # d: derivative of the chosen term
    if lp - old != min(max(lp - old, -20.0), 20.0):
        d = 0.0  # the ratio clamp is flat
    if a < 0 and -10 * a < l:
        l, d = -10 * a, 0.0
    return w * l, w * d


def test_train_tflops_uses_head_dim():
    """Qwen3 configs set head_dim apart from hidden / heads (chess 50M: 128, not 64); the FLOPs count follows it."""
    c = {"hidden_size": 512, "num_attention_heads": 8, "num_key_value_heads": 4, "num_hidden_layers": 2,
         "intermediate_size": 1536, "vocab_size": 85}
    s = torch.tensor([100, 300])
    assert fastrl.train_tflops({**c, "head_dim": 64}, s) == fastrl.train_tflops(c, s) < fastrl.train_tflops({**c, "head_dim": 128}, s)


def test_micro_batches_hold_whole_prompts_within_the_full_length_budget():
    """At full-length responses the micro-batches are rl.micro rows (2 prompts of 4); short responses fill a mini-batch
    in one; a long prompt starts a new micro-batch once the context would pass rl.micro full-length rows."""
    tr = argparse.Namespace(n=4, micro=8)
    mb = lambda lens, bounds=((0, 16), (16, 32)): [
        [(s.start, s.stop) for s in m] for m in fastrl.Trainer.micro_batches(tr, bounds, lens, 10, 100)]
    assert mb([100] * 32) == [[(0, 8), (8, 16)], [(16, 24), (24, 32)]]
    assert mb([2] * 32) == [[(0, 16)], [(16, 32)]]
    assert mb([2] * 12 + [100] * 4 + [2] * 16) == [[(0, 12), (12, 16)], [(16, 32)]]  # 16 rows x 110 > 8 x 110
    assert mb([100] * 12, ((0, 4), (4, 4), (4, 12))) == [[(0, 4)], [], [(4, 12)]]  # mini-batches of trained rows only


def test_ppo_tis_loss_matches_reference():
    """ppo_tis_loss and its gradient against reference_token on every token, with ratios on both sides of both clips,
    below the dual clip, TIS weights above the cap and log-ratios beyond the +-20 clamp; stats as token means."""
    torch.manual_seed(0)
    B, R, tokens = 24, 12, 77.0
    mask = (torch.arange(R) < torch.randint(1, R + 1, (B, 1))).double()
    logp = (-5 * torch.rand(B, R, dtype=torch.float64)).requires_grad_()
    old = logp.detach() + 0.3 * torch.randn(B, R, dtype=torch.float64)
    old[1, :5] = logp[1, :5].detach() - 3  # ratio e^3 > 10 under a negative advantage: the dual clip
    old[2, :3] = logp[2, :3].detach() + 25  # beyond the clamp
    rollout = old + 0.8 * torch.randn(B, R, dtype=torch.float64)
    rollout[0, :8] = old[0, :8] - 25
    adv = torch.randn(B, 1, dtype=torch.float64)
    adv[1] = -1.0
    adv = adv.expand(B, R) * mask
    loss, st = fastrl.ppo_tis_loss(logp, old, rollout, adv, mask, tokens, 2.0)
    (g,) = torch.autograd.grad(loss, logp)
    ref = [[reference_token(logp[i, t].item(), old[i, t].item(), rollout[i, t].item(), adv[i, t].item(), 2.0)
            if mask[i, t] else (0.0, 0.0) for t in range(R)] for i in range(B)]
    ref = torch.tensor(ref, dtype=torch.float64)
    torch.testing.assert_close(loss, ref[..., 0].sum() / tokens)
    torch.testing.assert_close(g, ref[..., 1] / tokens)
    rho = (logp.detach() - old).clamp(-20, 20).exp()
    per = lambda x: (x * mask).sum() / tokens
    torch.testing.assert_close(st[1], per(((rho < 0.8) & (adv < 0) | (rho > 1.28) & (adv > 0)).double()))
    torch.testing.assert_close(st[4], per(((old - rollout).clamp(-20, 20).exp() > 2.0).double()))
    assert st[1] > 0 and st[3] > 0 and st[4] > 0  # every branch was exercised


@gpus(1)
def test_early_stop(base, sudoku_data, tmp_path):
    """Validation scores 0.5, 0.5, 0.6, 0.6, 0.6: only a strictly greater score is a new best (step 4), and with patience
    2 (--patience) the run stops at the second validation after it without one (step 8)."""
    tr = fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path, 20)), "patience": 2}))
    scores = iter([0.5, 0.5, 0.6, 0.6, 0.6])
    tr.validate = lambda: {"val/score": next(scores)}
    tr.run()
    best = json.load(open(tmp_path / "best.json"))
    assert best["history"] == [[0, 0.5], [2, 0.5], [4, 0.6], [6, 0.6], [8, 0.6]] and best["best_step"] == 4
    assert json.load(open(tmp_path / "COMPLETE.json"))["reason"] == "early_stop"


@gpus(1)
def test_val_rollouts_and_collapse(base, sudoku_data, tmp_path):
    """--val-rollouts 192 at 4 prompts x 16 samples per step validates every 3 steps and records the cumulative TFLOPs
    of each validation; with --collapse 0.5 the run stops at the third validation in a row below half the first one's
    score (0.25: steps 9, 12, 15; the 0.2 at step 3 is followed by a 0.3, which resets the count)."""
    tr = fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path, 30)), "val_rollouts": 192, "collapse": 0.5}))
    scores = iter([0.5, 0.2, 0.3, 0.2, 0.1, 0.2])
    tr.validate = lambda: {"val/score": next(scores)}
    tr.run()
    best = json.load(open(tmp_path / "best.json"))
    assert [h[0] for h in best["history"]] == [t[0] for t in best["tflops"]] == [0, 3, 6, 9, 12, 15]
    flops = [t[1] for t in best["tflops"]]
    assert flops[0] == 0 and all(a < b for a, b in zip(flops, flops[1:]))
    done = json.load(open(tmp_path / "COMPLETE.json"))
    assert done["reason"] == "collapse" and done["last_step"] == 15 and done["flops_total_tflops"] == flops[-1]
    with pytest.raises(AssertionError):  # not a whole number of steps
        fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path / "x", 3)), "val_rollouts": 100}))


@gpus(1)
def test_val_at(base, sudoku_data, tmp_path):
    """--val-at 64 128 at 64 rollouts per step adds validations at steps 1 and 2 to the --val-rollouts ones."""
    tr = fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path, 4)), "val_rollouts": 192, "val_at": [64, 128]}))
    tr.validate = lambda: {"val/score": 0.5}
    tr.run()
    best = json.load(open(tmp_path / "best.json"))
    assert [h[0] for h in best["history"]] == [0, 1, 2, 3, 4] and best["skip_from_step"] == 0
    f = tr.flops  # sampling for every rollout; the update only for the trained ones
    assert f["total"] == f["gen"] + f["update_actor"] and f["gen"] > 0
    assert math.isclose(f["update_actor"] + f["update_skipped"], 3 * f["gen"], rel_tol=1e-6)  # one mini-batch: no pi_old forward; float32 sums
    with pytest.raises(AssertionError):  # not a whole number of steps
        fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path / "x", 3)), "val_at": [100]}))


@gpus(1)
def test_val_n_and_val_ckpts(base, sudoku_data, tmp_path):
    """--val-n sets the samples per validation puzzle (best.json records it); --save-val-ckpts keeps every validation's
    weights after step 0, named by sampled rollouts (64 per step here), the last ones equal to the final checkpoint's."""
    tr = fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path, 4)), "val_rollouts": 128, "val_n": 3,
                                              "save_val_ckpts": True}))
    tr.run()
    assert tr.r["val_n"] == 3 and json.load(open(tmp_path / "best.json"))["val_n"] == 3
    assert sorted(os.listdir(tmp_path / "ckpts")) == ["r00000128", "r00000256"]
    saved, _, w = load_model(str(tmp_path / "ckpts" / "r00000256"))
    final = torch.load(tmp_path / "ckpt.pt")["params"]
    assert all(torch.equal(w[k].float().cpu(), final[k].float().cpu()) for k in final)


@gpus(1)
def test_warmup_updates(base, sudoku_data, tmp_path):
    """--warmup-updates 6 with 4 mini-batches per step: the optimizer updates use lr x 1/6 .. 4/6 in step 1, 5/6 and then
    the full lr in step 2, and the full lr from then on."""
    tr = fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path, 3, minibatches=4)), "lr": 1e-3,
                                              "warmup_updates": 6, "patience": 1000, "micro": 16}))
    tr.validate = lambda: {"val/score": 0.5}
    seen, step = [], tr.scaler.step
    tr.scaler.step = lambda opt: (seen.append(opt.param_groups[0]["lr"]), step(opt))[1]
    tr.run()
    assert [round(x / 1e-3, 6) for x in seen] == [round(u / 6, 6) for u in range(1, 6)] + [1.0] * 7


@gpus(1)
def test_lr_decay(base, sudoku_data, tmp_path):
    """--warmup-updates 2 --lr-decay 0.1 over 6 one-update steps: lr x 1/2, 1, then a cosine reaching 0.1 at step 6; the
    logged actor/lr is the lr of the step's update; the schedule ends at --steps, so a resume to another --steps fails."""
    a = argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path, 6)), "lr": 1e-3, "warmup_updates": 2, "lr_decay": 0.1,
                              "patience": 1000})
    tr = fastrl.Trainer(a)
    tr.validate = lambda: {"val/score": 0.5}
    seen, logged, step, train_step = [], [], tr.scaler.step, tr.train_step
    tr.scaler.step = lambda opt: (seen.append(opt.param_groups[0]["lr"]), step(opt))[1]
    tr.train_step = lambda: (m := train_step(), logged.append(m["actor/lr"]))[0]
    tr.run()
    cosine = [0.1 + 0.9 * (1 + math.cos(math.pi * t / 4)) / 2 for t in range(1, 5)]
    assert [round(x / 1e-3, 6) for x in seen] == [0.5, 1.0] + [round(c, 6) for c in cosine] and logged == seen
    with pytest.raises(AssertionError, match=r"\['steps'\] differ"):
        fastrl.Trainer(argparse.Namespace(**{**vars(a), "steps": 8}))


@gpus(1)
def test_resume_guard_names_the_flags(base, sudoku_data, tmp_path):
    """A run resumed with another --seed, --batch or --warmup-updates is refused, by the flag's name; with the same ones
    and more --steps it goes on."""
    fastrl.Trainer(args(base, sudoku_data, tmp_path, 1)).run()
    a = args(base, sudoku_data, tmp_path, 2)
    for change in ({"seed": 4}, {"batch": 8, "micro": 32}, {"warmup_updates": 3}):
        with pytest.raises(AssertionError, match=rf"\['{next(iter(change))}'\] differ"):
            fastrl.Trainer(argparse.Namespace(**{**vars(a), **change}))
    tr = fastrl.Trainer(a)
    assert tr.step == 1
    tr.run()
    assert json.load(open(tmp_path / "COMPLETE.json"))["last_step"] == 2


@gpus(1)
@pytest.mark.parametrize("flags", [("minibatches", "lr", "n"), ("minibatches", "lr", "n", "teacher", "distill_loss",
                                                             "off_policy_steps", "lr_decay")], ids=["7b7e8dac", "86e2d561"])
def test_checkpoint_of_an_earlier_commit_loads(base, sudoku_data, tmp_path, flags):
    """ckpt.pt with the keys the oldest and the newest earlier commit with runs on S3 wrote (neither saved --batch,
    --seed, --warmup-updates or --steps; the oldest neither the distillation flags nor a teacher's TFLOPs) resumes at
    its step with its weights and runs on."""
    fastrl.Trainer(args(base, sudoku_data, tmp_path, 1)).run()
    s = torch.load(tmp_path / "ckpt.pt", map_location="cpu")
    keys = ("params", "opt", "scaler", "rng", "held", "step", "flops", "best", *flags)
    assert set(keys) < set(s)
    if "teacher" not in flags:
        del s["flops"]["teacher"]
    torch.save({k: s[k] for k in keys}, tmp_path / "ckpt.pt")
    tr = fastrl.Trainer(args(base, sudoku_data, tmp_path, 2))
    assert tr.step == 1 and all(torch.equal(tr.params[k].detach().cpu(), s["params"][k]) for k in tr.params)
    tr.run()
    assert json.load(open(tmp_path / "COMPLETE.json"))["last_step"] == 2 and tr.flops["teacher"] == 0


@gpus(1)
def test_best_restarts_with_new_validation_samples(base, sudoku_data, tmp_path):
    """rl.restart_best_on_val_n_change: a run resumed with another --val-n validates at once and tracks its best from
    there; best.json keeps the record so far as "previous", and that record's best weights move to best_hf_val<its n>."""
    data = str(tmp_path / "data")
    shutil.copytree(sudoku_data, data)
    with open(os.path.join(data, "meta.json")) as f:
        meta = json.load(f)
    meta["config"]["rl"]["restart_best_on_val_n_change"] = True
    with open(os.path.join(data, "meta.json"), "w") as f:
        json.dump(meta, f)
    out = tmp_path / "run"
    fastrl.Trainer(args(base, data, out, 2)).run()
    first = json.load(open(out / "best.json"))
    assert first["val_n"] == 4 and [h[0] for h in first["history"]] == [0, 2]
    tr = fastrl.Trainer(argparse.Namespace(**{**vars(args(base, data, out, 4)), "val_n": 3}))
    assert tr.step == 2 and tr.best == {**tr.new_best(), "previous": first, "skip_from_step": 2}
    assert (out / "best_hf_val4").is_dir() and not (out / "best_hf").exists()
    tr.run()
    best = json.load(open(out / "best.json"))
    assert best["val_n"] == 3 and best["previous"] == first and [h[0] for h in best["history"]] == [2, 4]
    assert load_model(str(out / "best_hf_val4"))[1]["rl"]["step"] == first["best_step"]
    assert load_model(str(out / "best_hf"))[1]["rl"]["step"] == best["best_step"] >= 2


@gpus(1)
def test_zero_overrides_the_config(base, sudoku_data, tmp_path):
    """0 is a value of --lr, --warmup-updates and --patience, not "the config's": at lr 0 no weight moves; with a 0-update
    warmup the first step runs at the full lr (rl.warmup's ramp starts it at 0); patience 0 ends the run at its first
    validation."""
    tr = fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path / "a", 1)), "lr": 0.0}))
    before = {k: p.detach().clone() for k, p in tr.params.items()}
    tr.run()
    assert tr.lr == 0 and all(torch.equal(tr.params[k].detach(), before[k]) for k in before)
    tr = fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path / "b", 1)), "lr": 1e-3, "warmup_updates": 0}))
    seen, step = [], tr.scaler.step
    tr.scaler.step = lambda opt: (seen.append(opt.param_groups[0]["lr"]), step(opt))[1]
    tr.run()
    assert tr.r["warmup"] > 1 and seen == [1e-3]
    fastrl.Trainer(argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path / "c", 4)), "patience": 0})).run()
    done = json.load(open(tmp_path / "c" / "COMPLETE.json"))
    assert done["reason"] == "early_stop" and done["last_step"] == 0


@gpus(1)
def test_micro_entry_is_asked_for(base, sudoku_data, tmp_path):
    """Without --micro the config must hold rl.micro for the prompts per mini-batch (here 1: it has 2 and 4)."""
    with pytest.raises(AssertionError, match="pass --micro"):
        fastrl.Trainer(args(base, sudoku_data, tmp_path, 1, minibatches=4))


@gpus(1)
def test_rejects_other_dataset(base, maze_data, tmp_path):
    with pytest.raises(AssertionError, match="another dataset config"):
        fastrl.Trainer(args(base, maze_data, tmp_path, 1))


def test_prompt_order_is_one_permutation_per_epoch():
    """Each epoch is a permutation; the order depends only on the seed."""
    o = fastrl.PromptOrder(100, 16, 3)
    epoch = [i for s in range(1, 7) for i in o(s)]
    assert len(set(epoch)) == 96
    assert list(fastrl.PromptOrder(100, 16, 3)(7)) == list(o(7))


def test_prompt_order_batch_of_several_epochs():
    """A batch larger than the split is whole epochs in a row, the same from a fresh order (a resume); a batch that
    is not a whole number of epochs is refused."""
    o = fastrl.PromptOrder(8, 16, 3)
    a, b = o(1), o(2)
    assert all(sorted(x[i:i + 8]) == list(range(8)) for x in (a, b) for i in (0, 8))
    assert list(fastrl.PromptOrder(8, 16, 3)(2)) == list(b) and list(a) != list(b)
    assert sorted(fastrl.PromptOrder(8, 8, 3)(5)) == list(range(8))
    with pytest.raises(AssertionError, match="whole number of epochs"):
        fastrl.PromptOrder(8, 12, 3)


def dp_update(a):
    """One fastrl training step's update (a.minibatches optimizer steps, a.micro-row micro-batches) from the base on a
    fixed random batch of 8 prompts x 16 samples, this rank's share of it (the prompts of each mini-batch split over the
    ranks, as train_step does); rank 0 saves AdamW's first moment (a fixed linear combination of the steps' clipped
    gradients) and the metrics to a.out. a.zero: prompts whose advantages are zero; a.train_all: they go through the
    model all the same (fastrl before it left them out)."""
    import torch.distributed as dist
    from tasks import EOS
    tr = object.__new__(fastrl.Trainer)
    tr.a, tr.rank, tr.world = argparse.Namespace(distill_loss="k1", off_policy_steps=0, lr_decay=None, **vars(a)), dist.get_rank(), dist.get_world_size()
    tr.step = 1
    tr.hf, tr.synth, w = load_model(a.base)
    tr.data = Dataset(a.data)
    tr.r, tr.micro = tr.data.cfg["rl"], a.micro
    tr.n = tr.r["n"]
    tr.model = fastrl.Qwen2(tr.hf)
    tr.model.fast = getattr(a, "ops", False)
    tr.params = {k: v.requires_grad_() for k, v in w.items()}
    tr.opt = torch.optim.AdamW(tr.params.values(), lr=1e-3, betas=(0.9, 0.999), weight_decay=0.01)
    tr.scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 16, growth_interval=400)
    if a.dtype == "float32":
        tr.weights16 = lambda: dict(tr.params)  # fp32 compute
    g = torch.Generator().manual_seed(0)
    G, n, R = 8, tr.r["n"], 40
    prompts = tr.data.prompts("dev", G)
    tok = torch.randint(len(tr.data.task.WORDS), (G * n, R), generator=g)
    lens = torch.randint(2, R, (G * n,), generator=g)
    tok[torch.arange(G * n), lens] = EOS
    mask = (torch.arange(R) <= lens[:, None])
    old = -3 * torch.rand(G * n, R, generator=g) * mask
    adv = torch.randn(G * n, 1, generator=g) * mask
    for z in getattr(a, "zero", ()):
        adv[z * n:(z + 1) * n] = 0
    if getattr(a, "train_all", False):
        fastrl.trained = lambda adv, n: torch.ones(len(adv) // n, dtype=torch.bool, device=adv.device)
    mine = torch.arange(G).reshape(a.minibatches, tr.world, -1)[:, tr.rank].reshape(-1)
    rows = (mine[:, None] * n + torch.arange(n)).reshape(-1)
    m, kept = tr.update(prompts[mine].cuda(), tok[rows].cuda(), old[rows].cuda(), adv[rows].cuda(), mask[rows].cuda())
    assert tr.opt.state_dict()["state"][0]["step"] == a.minibatches
    assert kept.tolist() == [a_.any().item() for a_ in adv[rows] != 0] or getattr(a, "train_all", False)
    if tr.rank == 0:
        torch.save({"moment": {k_: tr.opt.state[p]["exp_avg"] for k_, p in tr.params.items()}, "metrics": m}, a.out)


@gpus(2)
@pytest.mark.parametrize("minibatches", [1, 2])
@pytest.mark.parametrize("dtype,tol", [("float32", 1e-5), ("float16", 3e-3)])
def test_update_does_not_depend_on_micro_batches_or_gpus(base, sudoku_data, tmp_path, dtype, tol, minibatches):
    """The gradients of one training step (1 or 2 mini-batches of the 8 prompts x 16 samples; read back from AdamW's first
    moment) are the same with micro-batches of 32 or 64 samples, on 1 or 2 ranks, with --sort-rows (micro-batches of
    rows by length, each with its own prompt) and with --fast-ops (ops' kernels): each mini-batch's loss is its token
    mean however it is split. Compared: the first moment and the loss stats; fp32 compute up to float rounding, fp16 up to
    fp16 rounding (the split changes which partial sums round). Needs 2 visible GPUs."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    out = []
    for gpus, micro, sort, ops in ((1, 32, False, False), (1, 64, False, False), (2, 32, False, False), (1, 32, True, False),
                                   (2, 64, True, False), (1, 32, False, True), (2, 64, True, True)):
        a = argparse.Namespace(base=base, data=sudoku_data, out=str(tmp_path / f"w{gpus}_{micro}.pt"), batch=8, gpus=gpus,
                               dtype=dtype, micro=micro, minibatches=minibatches, warmup_updates=None, sort_rows=sort, fast=False, ops=ops)
        fastrl.launch(a, dp_update)
        out.append(torch.load(a.out))
    flat = lambda o: torch.cat([o["moment"][k].flatten() for k in sorted(o["moment"])])
    for o in out[1:]:
        rel = ((flat(out[0]) - flat(o)).norm() / flat(out[0]).norm()).item()
        print(f"{dtype} minibatches {minibatches}: gradient vs 1 rank, micro 32: {rel:.2e}")
        assert rel < tol
        for key in ("actor/pg_loss", "actor/grad_norm", "actor/ppo_kl", "actor/pg_clipfrac"):
            assert abs(out[0]["metrics"][key] - o["metrics"][key]) <= tol * max(1.0, abs(out[0]["metrics"][key])), key
    if minibatches == 2:  # the second mini-batch is off-policy
        assert out[0]["metrics"]["actor/ppo_kl"] != 0


@gpus(1)
@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize("zero", [(1, 6), (4, 5, 6, 7), tuple(range(8))])
def test_update_leaves_out_zero_advantage_groups(base, sudoku_data, tmp_path, zero, sort):
    """Groups with zero advantages do not go through the model, and the update is the one that trains them too: the same
    gradients (AdamW's first moment after the 2 mini-batches' steps), loss and gradient norm, in fp32 up to float
    rounding. Also when a whole mini-batch (prompts 4-7), or the whole batch, has zero advantages: its optimizer step
    runs on a zero gradient."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    out = []
    for train_all in (False, True):
        a = argparse.Namespace(base=base, data=sudoku_data, out=str(tmp_path / f"all{train_all}.pt"), batch=8, gpus=1,
                               dtype="float32", micro=32, minibatches=2, zero=zero, train_all=train_all, warmup_updates=None, sort_rows=sort, fast=False)
        fastrl.launch(a, dp_update)
        out.append(torch.load(a.out))
    flat = lambda o: torch.cat([o["moment"][k].flatten() for k in sorted(o["moment"])])
    assert (flat(out[0]) - flat(out[1])).norm().item() <= 1e-5 * flat(out[1]).norm().item()
    assert (flat(out[0]).norm().item() == 0) == (len(zero) == 8)
    for key in ("actor/pg_loss", "actor/grad_norm"):
        assert abs(out[0]["metrics"][key] - out[1]["metrics"][key]) <= 1e-5 * max(1.0, abs(out[1]["metrics"][key])), key


@gpus(2)
def test_two_rank_train_and_resume(base, sudoku_data, tmp_path):
    """A 2-rank run of 4 steps then resumed to 6 (validations every 2): both ranks take every collective path (validate,
    checkpoint, resume); rank 0 writes the files; the checkpoint holds each rank's RNG. Needs 2 visible GPUs."""
    a = lambda steps: argparse.Namespace(**{**vars(args(base, sudoku_data, tmp_path, steps)), "gpus": 2})
    fastrl.launch(a(4), fastrl.train)
    assert len(torch.load(tmp_path / "ckpt.pt", map_location="cpu")["rng"]) == 2
    fastrl.launch(a(6), fastrl.train)
    best = json.load(open(tmp_path / "best.json"))
    assert [h[0] for h in best["history"]] == [0, 2, 4, 6]
    assert json.load(open(tmp_path / "COMPLETE.json"))["last_step"] == 6
