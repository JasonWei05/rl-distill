"""Fast GRPO + PPO-clip + TIS on a synth task: the policy loss of the math RL recipe (docs/RECIPES.md 1.1) on the maze t3
setup (rl-distill-scripts/maze/rl/rl_tis_run.sh).

- Prompts are drawn in verl's order: a RandomSampler seeded with --seed over the train split, drop_last batches.
- rl.n samples per prompt at temperature 1 from the fp16 policy (model.Decoder); the log-prob and entropy of every
  sampled token are kept (the behaviour policy for TIS).
- Reward: the task's judge score (maze: a shortest path to the goal; sudoku: a valid completed grid; chess: the
  solution's moves in a well-formed response, tasks.Chess), or with --reward another of its outcomes (chess: strict is
  the score, the name the runs before 2026-12-18 trained on; lenient is the released reward they validated on).
- GRPO advantage: (r - group mean) / (group unbiased std + 1e-6). A group whose samples all score the same has zero
  advantages and no gradient: it is sampled and judged but left out of the update's forward and backward passes
  (trained), and its tokens still count in the mini-batch's token mean. The training TFLOPs count sampling for every
  rollout and the update (with the pi_old forward) for the trained ones only; tflops/update_skipped is the rest.
- --minibatches k optimizer steps per batch (the batch's prompts in k consecutive mini-batches, one pass). pi_old is
  the policy before the step's first update. Each token's loss is the PPO clip loss max(-A rho, -A clip(rho, 1 - 0.2,
  1 + 0.28)), rho = pi / pi_old, bounded by -10 A for A < 0 (dual clip), times the detached token TIS weight
  min(pi_old / pi_rollout, rl.tis_cap), and its token-mean is over the whole mini-batch: summed over micro-batches
  (whole prompts, as many as hold no more context than rl.micro[prompts per mini-batch] samples of full-length
  responses: few long responses, many short ones) and ranks and divided by the mini-batch's token count, so the update
  does not depend on the micro-batch size or the number of GPUs (--sort-rows: the micro-batches are a mini-batch's
  trained rows by context length, longest first, each row with its own prompt, so rows of like length share a forward
  and little of it is padding; --fast-ops: the forward and backward take the norms, the rotations and the MLP gates
  in one pass each, ops.py; both give the same update up to float rounding). With one mini-batch the ratio is 1 and the
  gradient is -A min(pi / pi_rollout, cap) grad log pi. Master weights are fp32; the forward and
  backward run in fp16 under a dynamic loss scale (2^16, growth every 400 steps). Grad-norm clip 1.0, AdamW (0.9, 0.999),
  weight decay 0.01, lr (rl.lr, or --lr) * min(1, (step - 1) / rl.warmup) for every update of a step; with
  --warmup-updates W instead lr * min(1, u / W) for the u-th optimizer update of the run (u = 1, 2, ...; W = 0: the
  full lr from the first); with also --lr-decay F the lr then falls on a cosine from lr to F x lr at the run's last
  update (--steps).
- Chess (a scripted multi-turn task, tasks.Chess): prompts from rl.split, rollouts with the environment's replies fed
  after each call (model.Decoder), the loss and the advantage on the sampled tokens only; --n overrides rl.n, --micro
  rl.micro, --decode-mem-gb decode.mem_gb, --decode-rows, --decode-admit, --decode-kernel: the sampler's row layout,
  admission width and read kernel (model.Decoder rows, admit, kernel: the same sampling distribution, other draws).
  --fast: --decode-rows --decode-kernel --sort-rows --fast-ops, the fastest setting on every model and batch size
  measured (PROGRESS_LOG.md, 2026-11-25, "chess RL speed"). The plans pass --fast alone; its four parts and
  --decode-admit are flags of their own so that bench/bench_step.py can time a step with any of them.
- Validation at step 0 and every rl.test_freq steps (--val-rollouts R: every R sampled rollouts instead, the same
  compute budgets for every batch size; --val-at: at these rollout counts too; --val-n: samples per puzzle instead of
  rl.val_n; --save-val-ckpts: the weights at every validation after step 0 in ckpts/r<rollouts>/) on the first rl.val_prompts prompts of rl.val_split (dev), every
  rl.val_stride-th (1), x rl.val_n samples. Writes
  best.json (with the cumulative training TFLOPs at every validation), best_hf/ (the best validation score's weights)
  and COMPLETE.json, and checkpoints at every validation (resumed in place, with the flags that set the samples and the
  updates as they were: resume_mismatch). With rl.restart_best_on_val_n_change, a run resumed with another --val-n
  tracks its best afresh (restart_best): best.json keeps the record so far as "previous", and that record's best_hf/
  moves to best_hf_val<its val_n>/.
- The run ends at --steps, after rl.patience validations without a new best (early_stop; with rl.tie_resets_patience a
  validation that ties the best counts as one), or, with --collapse F, after COLLAPSE_VALS validations in a row below
  F x the first validation score of the record (collapse): the run's step-0 score, or, once the record has restarted,
  the score of the validation at the restart.
- --teacher DIR: on-policy distillation (docs/RECIPES.md 3, PG-k1) instead of GRPO. The teacher (fp16, same vocabulary
  and dataset build) scores the sampled tokens in the update's micro-batches, and each token's advantage is its own
  clip(log pi_teacher - log pi_rollout, -5, 5), the negative k1 estimate of KL(pi || pi_teacher): no reward, no group
  normalisation, every row trained. The loss, TIS, mini-batches and warmup are the RL ones above; the judge scores are
  logged only. The teacher's forward counts in the training TFLOPs (tflops/teacher) and its time in timing_s/reward.
  --distill-loss rkl: instead of the policy gradient, each sampled token's loss is the exact reverse KL of the next-token
  distributions there, sum_v pi(v) (log pi(v) - log pi_teacher(v)) over the whole vocabulary (the teacher's full
  distribution read in the update's micro-batches; the states are the sampled ones, not differentiated), token-meaned
  over the mini-batch like the RL loss; no clip, no TIS. Logged as distill/rkl (the same token mean, before the update).
  --distill-loss fkl: the same with the exact forward KL, sum_v pi_teacher(v) (log pi_teacher(v) - log pi(v)); distill/fkl.
  Every validation with a teacher also logs val/rkl: the exact reverse KL of the student to its teacher, token-meaned
  over the response tokens of the same samples val/score judges (whatever the loss), so it compares across recipes.
  --off-policy-steps N: off-policy distillation first: steps 1..N sample their rollouts from the teacher (its own
  model.Decoder) and minimise the exact forward KL on the teacher's sequences (distill/fkl); later steps sample from the
  student and use --distill-loss. With --warmup-updates W the lr ramps again over the first W updates after the switch
  (the optimizer state carries over), and --lr-decay decays it over each phase.
- --gpus K > 1: data parallel. Each rank samples, judges and updates on its 1/K of every mini-batch's prompts (and of
  the validation prompts) with its own sampling seed; gradients are averaged before each optimizer step, so the updates
  equal the one-GPU updates on the same samples. Rank 0 writes files.

    python fastrl.py --base <sft run>/tune/p3 --data /tmp/synth/data/maze33 --out /tmp/synth/rl/<name> --batch 64 --seed 2
"""

import argparse
import math
import os
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import wandb

from data import Dataset, same_build
from files import append_jsonl, atomic, trim_jsonl, write_json
from model import Decoder, Qwen2, evaluate, half, load_model, response_mask, sampled_mask, save_model
from supervised import all_sum
from tasks import ENV, EOS, first_true

ES_METRIC = "val/score"
METRICS = "metrics.jsonl"  # the run dir's own copy of every row logged to W&B (Trainer.log)
COLLAPSE_VALS = 3  # --collapse: this many validations in a row below the threshold end the run
K1_CLIP = 5.0  # --teacher: the per-token advantage clip (MOPD's, docs/RECIPES.md 3.1)


def grpo_advantage(scores, n):
    """verl compute_grpo_outcome_advantage for consecutive groups of n: (r - mean) / (unbiased std + 1e-6), (B,)."""
    g = scores.view(-1, n)
    return ((g - g.mean(1, keepdim=True)) / (g.std(1, keepdim=True) + 1e-6)).view(-1)


CLIP_LOW, CLIP_HIGH, CLIP_C = 0.2, 0.28, 10.0  # the math RL recipe's PPO clip range and dual clip
STATS = ("actor/pg_loss", "actor/pg_clipfrac", "actor/ppo_kl", "actor/pg_clipfrac_lower", "rollout_corr/tis_capped_frac",
         "rollout_corr/log_ratio_old_rollout")


def trained(adv, n):
    """The groups (consecutive n rows of adv, (B, R)) with a nonzero advantage, (B / n,) bool: the update runs on them."""
    return (adv != 0).view(len(adv) // n, -1).any(1)


def ppo_tis_loss(logp, old_logp, rollout_logp, adv, mask, tokens, cap):
    """The math recipe's per-token loss (module docstring; both log-ratios clamped to +-20, the TIS weight detached),
    summed over these tokens and divided by `tokens` (pass the mini-batch's token count over all ranks / ranks), and the
    STATS on the same scale (sums over the micro-batches and the mean over ranks give mini-batch token means)."""
    log_ratio = (logp - old_logp).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    loss1, loss2 = -adv * ratio, -adv * ratio.clamp(1 - CLIP_LOW, 1 + CLIP_HIGH)
    clipped = torch.maximum(loss1, loss2)
    pg = torch.where(adv < 0, torch.minimum(-adv * CLIP_C, clipped), clipped)
    is_log_ratio = (old_logp - rollout_logp).clamp(-20.0, 20.0)
    total = lambda x: (x * mask).sum() / tokens
    loss = total(pg * is_log_ratio.exp().clamp(max=cap))
    return loss, torch.stack([loss.detach(), total((loss2 > loss1).float()), total(-log_ratio.detach()),
                              total(((clipped > -adv * CLIP_C) & (adv < 0)).float()),
                              total((is_log_ratio.exp() > cap).float()), total(is_log_ratio)])


def kl_loss(logp, teacher_logp, mask, tokens, forward=False):
    """--distill-loss rkl / fkl: the exact per-token reverse KL, sum_v pi(v) (log pi(v) - log pi_teacher(v)), or forward
    KL (teacher and student swapped), of the full next-token log-probs (rows, r, vocab), summed over the mask and divided
    by `tokens` (as ppo_tis_loss), and the STATS on that scale (the KL in actor/pg_loss's place, the clip and TIS stats
    zero)."""
    p, q = (teacher_logp, logp) if forward else (logp, teacher_logp)
    kl = (p.exp() * (p - q)).sum(-1)
    loss = (kl * mask).sum() / tokens
    return loss, torch.cat([loss.detach()[None], loss.new_zeros(len(STATS) - 1)])


class PromptOrder:
    """verl's train prompts per step: an epoch of RandomSampler(generator seeded with seed) is one torch.randperm, plus a
    second one it draws for the remainder slice [:0] when the epoch runs out; batches drop the remainder. A batch of
    more prompts than the split holds (a data-constrained split; a whole number of epochs: asserted) is that many
    epochs in a row, each drawn the same way."""

    def __init__(self, n, batch, seed):
        self.n, self.batch, self.gen, self.perm, self.epoch = n, batch, torch.Generator().manual_seed(seed), None, -1
        assert batch <= n or batch % n == 0, f"a batch of {batch} prompts of a split of {n}: not a whole number of epochs"

    def epoch_perm(self, epoch):
        while self.epoch < epoch:
            self.perm, _ = torch.randperm(self.n, generator=self.gen), torch.randperm(self.n, generator=self.gen)
            self.epoch += 1
        return self.perm

    def __call__(self, step):
        if self.batch > self.n:
            k = self.batch // self.n
            return torch.cat([self.epoch_perm((step - 1) * k + j) for j in range(k)]).numpy()
        epoch, i = divmod(step - 1, self.n // self.batch)
        return self.epoch_perm(epoch)[i * self.batch:(i + 1) * self.batch].numpy()


def train_tflops(c, seqlens):
    """verl FlopsCounter._estimate_qwen2_flops (forward + backward) in TFLOPs for sequences of the given lengths."""
    H, h, kvh, nl = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["num_hidden_layers"]
    d = c.get("head_dim") or H // h  # Qwen3 sets it apart from H / h (chess 50M / 100M: 128, not 64)
    dense = (H * c["intermediate_size"] * 3 + H * (h * d + 2 * kvh * d + h * d)) * nl + c["vocab_size"] * H * 2
    s = seqlens.double()
    return float(6 * dense * s.sum() + 12 * (s * s).sum() * d * h * nl) / 1e12


def all_mean(x):
    """The mean over ranks of a tensor (every rank holds the same number of samples)."""
    dist.all_reduce(x, op=dist.ReduceOp.AVG)
    return x


def track(best, step, value, tflops, collapse=None, tie_resets=False):
    """Add a validation (its step, score and the cumulative training TFLOPs) to the record `best`; True if it is a new
    best (strictly greater). Otherwise it counts against the patience, unless it ties the best and tie_resets
    (rl.tie_resets_patience: the count starts again; the best stays the first to reach the score). With collapse F,
    "low" counts the validations in a row below F x the record's first validation score (a restarted record's first
    validation is the one at the restart, not the run's step 0)."""
    best["history"].append([step, value])
    best.setdefault("tflops", []).append([step, tflops])
    best["low"] = best.get("low", 0) + 1 if collapse and value < collapse * best["history"][0][1] else 0
    improved = best["best_value"] is None or value > best["best_value"]
    if improved:
        best.update(best_value=value, best_step=step, since_best=0)
    elif tie_resets and value == best["best_value"]:
        best["since_best"] = 0
    else:
        best["since_best"] += 1
    return improved


PAD_MODES = ("end", "keep", "drop")


def pad_mode(a, hf):
    """What a sampled pad does in a rollout (--pad): --keep-pad is --pad keep; without either, "end" where rollouts
    follow a script (the base names an env_token_id: chess, whose pad is a word, <bos>) and "drop" elsewhere (the other
    tasks' samplers never read it)."""
    assert not a.keep_pad or a.pad in (None, "keep"), "--keep-pad is --pad keep"
    return "keep" if a.keep_pad else a.pad or ("end" if hf.get("env_token_id") is not None else "drop")


def resume_mismatch(s, a, lr, n, rl):
    """The flags (as checkpoint keys) that a run resuming from the checkpoint s does not repeat, of those that set its
    samples and updates. A checkpoint from before a flag existed ran without it (one mini-batch, rl.lr, rl.n, no teacher,
    k1, no off-policy steps, no decay); its --pad is "keep" if it saved keep_pad (the runs of 2026-12-16 and 17 with
    --keep-pad), else "drop". One from before --batch / --seed / --warmup-updates / --steps were saved is not checked for
    them. --steps is the end of the --lr-decay schedule: without --lr-decay a resumed run may run longer."""
    old = {"minibatches": 1, "lr": rl["lr"], "n": rl["n"], "teacher": None, "distill_loss": "k1", "off_policy_steps": 0,
           "lr_decay": None, "pad": "keep" if s.get("keep_pad") else "drop"}
    now = {"minibatches": a.minibatches, "lr": lr, "n": n, "teacher": a.teacher, "distill_loss": a.distill_loss,
           "off_policy_steps": a.off_policy_steps, "lr_decay": a.lr_decay, "batch": a.batch, "seed": a.seed,
           "warmup_updates": a.warmup_updates, "pad": a.pad, **({} if a.lr_decay is None else {"steps": a.steps})}
    return [k for k, v in now.items() if s.get(k, old.get(k, v)) != v]


class Trainer:
    def __init__(self, a):
        self.a, self.rank, self.world = a, dist.get_rank(), dist.get_world_size()
        assert a.batch % (self.world * a.minibatches) == 0, (a.batch, self.world, a.minibatches)
        self.hf, self.synth, weights = load_model(a.base)
        a.pad = pad_mode(a, self.hf)
        self.data = Dataset(a.data)
        assert same_build(self.synth["config"], self.data.cfg), "the base was trained on another dataset config"
        self.task, self.r = self.data.task, {**self.data.cfg["rl"], **({} if a.patience is None else {"patience": a.patience})}
        assert self.r["val_prompts"] % self.world == 0, (self.r["val_prompts"], self.world)
        micro = self.r.get("micro", {})  # samples per micro-batch by prompts per mini-batch (the chess configs have none)
        assert a.micro or str(a.batch // a.minibatches) in micro, \
            f"rl.micro has no entry for {a.batch // a.minibatches} prompts per mini-batch (it has {sorted(micro, key=int)}): pass --micro"
        self.n, self.micro = a.n or self.r["n"], a.micro or micro[str(a.batch // a.minibatches)]
        self.model = Qwen2(self.hf)
        self.model.fast = a.fast_ops or a.fast
        self.teacher = None
        assert a.teacher or (a.distill_loss == "k1" and not a.off_policy_steps), "--distill-loss rkl / fkl and --off-policy-steps need --teacher"
        assert a.lr_decay is None or a.warmup_updates, "--lr-decay needs --warmup-updates"
        if a.teacher:
            self.teacher_hf, t_synth, t_weights = load_model(a.teacher)
            assert self.teacher_hf["vocab_size"] == self.hf["vocab_size"], "the teacher has another vocabulary"
            assert same_build(t_synth["config"], self.data.cfg), "the teacher was trained on another dataset config"
            self.teacher, self.teacher_w = Qwen2(self.teacher_hf), half(t_weights)
            self.teacher.fast = self.model.fast
        self.params = {k: v.requires_grad_() for k, v in weights.items()}
        self.lr = self.r["lr"] if a.lr is None else a.lr
        if a.val_n:
            self.r["val_n"] = a.val_n
        if a.val_rollouts:
            assert a.val_rollouts % (a.batch * self.n) == 0, (a.val_rollouts, a.batch, self.n)
            self.r["test_freq"] = a.val_rollouts // (a.batch * self.n)
        assert all(x % (a.batch * self.n) == 0 for x in a.val_at), (a.val_at, a.batch, self.n)
        self.val_at = {x // (a.batch * self.n) for x in a.val_at}
        self.opt = torch.optim.AdamW(self.params.values(), lr=self.lr, betas=(0.9, 0.999), weight_decay=0.01)
        self.scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 16, growth_interval=400)
        decode = {**self.data.cfg["decode"], **({"mem_gb": a.decode_mem_gb} if a.decode_mem_gb else {}),
                  "rows": a.decode_rows or a.fast, "admit": a.decode_admit, "kernel": a.decode_kernel or a.fast,
                  "keep_pad": a.pad != "drop", "pad_ends": a.pad == "end"}
        self.decoder = Decoder(self.model, **decode)
        self.teacher_decoder = Decoder(self.teacher, **decode) if a.off_policy_steps else None
        self.train = self.data.split(self.r.get("split", "train"))[:, :self.data.prompt_len]
        V = self.r["val_prompts"] // self.world
        val = self.data.val_prompts()
        assert len(val) == self.r["val_prompts"] and len(val) % self.world == 0, (len(val), self.r["val_prompts"], self.world)
        self.val = val[self.rank * V:(self.rank + 1) * V].cuda()
        self.val_parsed = self.task.parse(self.val)
        self.order = PromptOrder(len(self.train), a.batch, a.seed)
        self.step, self.flops = 0, {"gen": 0.0, "update_actor": 0.0, "update_skipped": 0.0, "teacher": 0.0, "total": 0.0}
        self.best = self.new_best()
        os.makedirs(a.out, exist_ok=True)
        self.ckpt = os.path.join(a.out, "ckpt.pt")
        if os.path.exists(self.ckpt):
            s = torch.load(self.ckpt, map_location="cpu")
            with torch.no_grad():
                for k, p in self.params.items():
                    p.copy_(s["params"][k])
            self.opt.load_state_dict(s["opt"])
            self.scaler.load_state_dict(s["scaler"])
            assert len(s["rng"]) == self.world, "resume with the same number of GPUs"
            differ = resume_mismatch(s, a, self.lr, self.n, self.r)
            assert not differ, ("resume with the same --minibatches / --lr / --n / --teacher / --distill-loss / "
                                "--off-policy-steps / --lr-decay / --batch / --seed / --warmup-updates / --pad (a run "
                                "with --keep-pad: keep; one from before 2026-12-18 without it: drop) (and --steps, with "
                                f"--lr-decay): {differ} differ from the checkpoint")
            torch.cuda.set_rng_state(s["rng"][self.rank])
            self.step, self.flops, self.best = s["step"], s["flops"], s["best"]
            self.decoder.held = s.get("held", [None] * self.world)[self.rank]  # the sampler's chunks as in the saved run
            if self.r.get("restart_best_on_val_n_change") and self.best.get("val_n") != self.r["val_n"]:
                self.restart_best()
        else:
            torch.manual_seed(a.seed + 1000 * self.rank)
        if self.rank == 0:  # a resumed run logs the steps after its checkpoint again
            trim_jsonl(os.path.join(a.out, METRICS), lambda row: row["step"] <= self.step)
        # a run from before the update left zero-advantage groups out counted their TFLOPs up to here (rls_report.py)
        self.best.setdefault("skip_from_step", self.step)
        wandb.init(project=a.wandb_project, id=a.wandb_id, name=a.wandb_id, resume="allow", dir=a.out,
                   mode=None if self.rank == 0 else "disabled",
                   config={**vars(a), "rl": self.r, "base_synth": {k: v for k, v in self.synth.items() if k != "config"}})

    def new_best(self):
        return {"metric": ES_METRIC, "best_value": None, "best_step": None, "since_best": 0, "history": [],
                "val_n": self.r["val_n"]}

    def restart_best(self):
        """A new validation estimator (another val_n): the best so far is not comparable. It stays in the record as
        "previous", and the best (and the patience) are tracked afresh from a validation at once (run()). That validation
        writes best_hf, so the best so far's weights move to best_hf_val<its val_n> first, unless that exists: a run
        killed before its next checkpoint restarts again, and its best_hf is then the new record's."""
        best_hf, kept = (os.path.join(self.a.out, f"best_hf{x}") for x in ("", f"_val{self.best.get('val_n', '')}"))
        if self.rank == 0 and os.path.exists(best_hf) and not os.path.exists(kept):
            os.replace(best_hf, kept)
        self.best = {**self.new_best(), "previous": self.best}

    def off_policy(self):
        return self.step <= self.a.off_policy_steps

    def lr_scale(self, u, updates):
        """The lr multiplier of a phase's u-th of `updates` optimizer updates: the linear warmup over --warmup-updates, then
        constant or, with --lr-decay F, a cosine from 1 down to F at the last update."""
        w, f = self.a.warmup_updates, self.a.lr_decay
        if u <= w or f is None:
            return min(1.0, u / w)
        return f + (1 - f) * (1 + math.cos(math.pi * (u - w) / (updates - w))) / 2

    def loss(self):
        """This step's distillation loss: the forward KL off-policy, --distill-loss after."""
        return "fkl" if self.off_policy() else self.a.distill_loss

    def weights16(self):
        """The fp16 compute copy of the fp32 master weights; differentiable, so gradients reach the masters in fp32."""
        return {k: p.half() for k, p in self.params.items()}

    def validate(self):
        out = evaluate(self.task, self.decoder, half(self.params), self.val, self.val_parsed, self.r["val_n"],
                       extra=None if self.teacher is None else self.val_kl)
        means = dict(zip(out, all_mean(torch.tensor(list(out.values()), device="cuda")).tolist()))
        if self.teacher is not None:
            means["rkl"] = means.pop("rkl_sum") / means.pop("rkl_tokens")
        return {f"val/{k}": x for k, x in means.items()}

    @torch.no_grad()
    def val_kl(self, prompts, tok, script):
        """Per validation sample (val_n per prompt): the exact reverse KL of the student to its teacher summed over its
        response tokens, and their number (validate takes the token mean)."""
        torch.cuda.empty_cache()  # the sampler's caches go back to the GPU
        n, w = self.r["val_n"], half(self.params)
        mask = response_mask(tok) if script is None else sampled_mask(tok, self.hf["pad_token_id"])
        plen = None if script is None else script["plen"]
        lens = (mask.shape[1] - first_true(mask.flip(1))).clamp(min=2).tolist()
        Lp = prompts.shape[1] if plen is None else int(plen.max())
        kl = torch.zeros(len(tok), device=tok.device)
        for s in self.micro_batches([(0, len(tok))], lens, Lp, mask.shape[1], n)[0]:
            g, r = slice(s.start // n, s.stop // n), max(lens[s])
            inputs = (prompts[g], tok[s, :r] % ENV, n, None if plen is None else plen[g])
            logp = self.model.train_logprobs(w, *inputs, full=True)
            teacher_logp = self.teacher.train_logprobs(self.teacher_w, *inputs, full=True)
            kl[s] = ((logp.exp() * (logp - teacher_logp)).sum(-1) * mask[s, :logp.shape[1]]).sum(1)
        return {"rkl_sum": kl, "rkl_tokens": mask.sum(1).float()}

    def micro_batches(self, bounds, lens, Lp, R, n=None):
        """Each mini-batch's (rows [start, stop) of bounds; none if empty) micro-batches: consecutive whole prompts (n
        rows each, default --n) while their rows, at the longest response among them, hold no more context than self.micro rows of
        full-length responses (Lp + R tokens each), the configured micro-batch's memory (train_logprobs holds every row's
        prompt and response)."""
        n, cap, out = n or self.n, self.micro * (Lp + R), []
        for start, stop in bounds:
            mb, a, top = [], start, 0
            for g in range(start, stop, n):
                top_g = max(top, *lens[g:g + n])
                if g > a and (g + n - a) * (Lp + top_g) > cap:
                    mb.append(slice(a, g))
                    a, top_g = g, max(lens[g:g + n])
                top = top_g
            out.append(mb + [slice(a, stop)] if stop > start else [])
        return out

    def micro_rows(self, bounds, ctx, Lp, R):
        """micro_batches for rows in any order: each mini-batch's rows (sorted by ctx, their context lengths, longest
        first) in consecutive runs that hold no more context, at the run's longest, than self.micro rows of Lp + R."""
        cap, out = self.micro * (Lp + R), []
        for start, stop in bounds:
            mb, a = [], start
            while a < stop:
                b = min(stop, a + max(1, cap // ctx[a]))
                mb.append(slice(a, b))
                a = b
            out.append(mb)
        return out

    @torch.no_grad()
    def teacher_logprobs(self, prompts, tok, mask, plen=None):
        """log pi_teacher (float32, tok's shape; meaningful on the trained tokens only) of the sampled tokens, in the
        update's micro-batches of whole prompts."""
        n, out = self.n, torch.zeros(tok.shape, device=tok.device)
        lens = (mask.shape[1] - first_true(mask.flip(1))).clamp(min=2).tolist()
        Lp = prompts.shape[1] if plen is None else int(plen.max())
        for s in self.micro_batches([(0, len(tok))], lens, Lp, mask.shape[1])[0]:
            g, r = slice(s.start // n, s.stop // n), max(lens[s])
            out[s, :r] = self.teacher.train_logprobs(self.teacher_w, prompts[g], tok[s, :r] % ENV, n,
                                                     None if plen is None else plen[g])
        return out

    def update(self, prompts, tok, rollout_logp, adv, mask, plen=None):
        """The step's a.minibatches optimizer steps on this rank's rows (grouped n per prompt; mini-batch j = the j-th
        1/k of them; plen: the prompts' lengths, if right-padded). Only the trained groups (a nonzero advantage) go
        through the model; a mini-batch's token mean is over all its rows, and one without a trained row still takes its
        optimizer step, on a zero gradient. Returns the actor metrics, means over the mini-batches (the loss stats: sums
        over the trained rows' tokens over the mini-batch's token count), and the trained rows ((rows,) bool)."""
        n, k = self.n, self.a.minibatches
        M = len(tok) // k  # rows per mini-batch
        assert M % n == 0, (len(tok), k, n)
        tokens = [all_sum(mask[j * M:(j + 1) * M].sum().float()) / self.world for j in range(k)]
        Lp = prompts.shape[1] if plen is None else int(plen.max())
        keep = trained(adv, n)
        rows = keep.repeat_interleave(n)
        stops = (n * keep.view(k, -1).sum(1).cumsum(0)).tolist()  # the mini-batches' trained rows, consecutive
        prompts, tok, rollout_logp, adv, mask = prompts[keep], tok[rows], rollout_logp[rows], adv[rows], mask[rows]
        plen = None if plen is None else plen[keep]
        lens = (mask.shape[1] - first_true(mask.flip(1))).clamp(min=2)  # through the last trained token
        bounds = list(zip([0, *stops], stops))
        if self.a.sort_rows or self.a.fast:  # each mini-batch's rows by context, longest first; of[row]: its prompt
            ctx = lens + (Lp if plen is None else plen.repeat_interleave(n))
            order = torch.cat([a + ctx[a:b].argsort(descending=True, stable=True) for a, b in bounds] or [ctx[:0]])
            tok, rollout_logp, adv, mask, lens, of = tok[order], rollout_logp[order], adv[order], mask[order], lens[order], order // n
            micro, lens = self.micro_rows(bounds, ctx[order].tolist(), Lp, mask.shape[1]), lens.tolist()

            def logprobs(w, s, model=self.model, full=False):
                g, each = of[s].unique(return_inverse=True)
                return model.train_logprobs(w, prompts[g], tok[s, :max(lens[s])] % ENV, each, *(
                    () if plen is None else (plen[g], torch.tensor(lens[s], device=tok.device))), full=full)
        else:
            lens = lens.tolist()
            micro = self.micro_batches(bounds, lens, Lp, mask.shape[1])
            g = lambda s: slice(s.start // n, s.stop // n)
            logprobs = lambda w, s, model=self.model, full=False: model.train_logprobs(  # >= 1 response query
                w, prompts[g(s)], tok[s, :max(lens[s])] % ENV, n, None if plen is None else plen[g(s)], full=full)
        with torch.no_grad():  # pi_old of the later mini-batches (the first reads its own log-probs, before any update)
            w = self.weights16()
            old = {s.start: logprobs(w, s) for mb in micro[1:] for s in mb}
        stats, norms = [], []
        for j in range(k):
            st = torch.zeros(len(STATS), device=tok.device)
            if not micro[j]:  # no trained row here: the loss scale is set on first use, which unscale_ needs
                self.scaler.scale(torch.zeros((), device=tok.device))
            for s in micro[j]:
                logp = logprobs(self.weights16(), s, full=self.loss() != "k1")
                r = logp.shape[1]
                if self.loss() != "k1":
                    with torch.no_grad():
                        teacher_logp = logprobs(self.teacher_w, s, self.teacher, True)
                    loss, st_s = kl_loss(logp, teacher_logp, mask[s, :r].float(), tokens[j], self.loss() == "fkl")
                else:
                    loss, st_s = ppo_tis_loss(logp, old[s.start] if j else logp.detach(), rollout_logp[s, :r], adv[s, :r],
                                              mask[s, :r].float(), tokens[j], self.r["tis_cap"])
                self.scaler.scale(loss).backward()
                st = st + st_s
            for p in self.params.values():
                if p.grad is None:  # no trained row on this rank
                    p.grad = torch.zeros_like(p)
                all_mean(p.grad)
            self.scaler.unscale_(self.opt)
            norms.append(torch.nn.utils.clip_grad_norm_(self.params.values(), 1.0))
            if self.a.warmup_updates:  # the schedule per optimizer update, not per step, again from the on-policy switch
                start, end = (0, self.a.off_policy_steps) if self.off_policy() else (self.a.off_policy_steps, self.a.steps)
                for group in self.opt.param_groups:
                    group["lr"] = self.lr * self.lr_scale((self.step - 1 - start) * k + j + 1, (end - start) * k)
            self.scaler.step(self.opt)
            self.scaler.update()
            self.opt.zero_grad(set_to_none=True)
            stats.append(all_mean(st))
        return {**dict(zip(STATS, torch.stack(stats).mean(0).tolist())), "actor/grad_norm": torch.stack(norms).mean().item()}, rows

    def train_step(self):
        n = self.n
        t0 = time.perf_counter()
        mine = self.order(self.step).reshape(self.a.minibatches, self.world, -1)[:, self.rank].reshape(-1)
        prompts = torch.from_numpy(self.train[mine]).cuda().long()
        parsed = self.task.parse(prompts)
        script = parsed.get("script")
        sampler, w = (self.teacher_decoder, self.teacher_w) if self.off_policy() else (self.decoder, half(self.params))
        tok, logp, ent = sampler.generate(w, prompts, n, **({"script": script} if script else {}))
        # the trained tokens: through EOS, or (scripted) the sampled ones (environment tokens are + ENV, done rows pad,
        # a pad sampled under --pad end / keep pad + KEPT)
        mask = response_mask(tok) if script is None else sampled_mask(tok, self.hf["pad_token_id"])
        torch.cuda.empty_cache()  # the sampler's caches go back to the GPU: the update allocates its own sizes
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        out = self.task.judge(tok, parsed, torch.arange(len(prompts), device="cuda").repeat_interleave(n))
        plen = None if script is None else script["plen"]
        if self.teacher is None:
            adv = grpo_advantage(out[self.a.reward], n)[:, None] * mask
        elif self.loss() != "k1":  # the loss is the update's exact KL; a nonzero "advantage" only marks every row trained
            adv = mask.float()
        else:
            k1 = (logp - self.teacher_logprobs(prompts, tok, mask, plen)) * mask
            adv = -k1.clamp(-K1_CLIP, K1_CLIP)
        g = out[self.a.reward].view(-1, n)
        groups = torch.stack([(g.min(1).values == g.max(1).values) & (g.max(1).values <= 0),
                              (g.min(1).values == g.max(1).values) & (g.min(1).values >= 1),
                              g.min(1).values != g.max(1).values]).float().mean(1)  # all zero, all one, mixed
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        lr = self.lr * (min(1.0, (self.step - 1) / self.r["warmup"]) if self.r["warmup"] and self.a.warmup_updates is None else 1.0)
        for group in self.opt.param_groups:
            group["lr"] = lr
        metrics, rows = self.update(prompts, tok, logp * mask, adv, mask, plen)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        seqlens = (prompts.shape[1] if plen is None else plen.repeat_interleave(n)) + mask.shape[1] - first_true(mask.flip(1))
        later = torch.arange(len(seqlens), device="cuda") >= len(seqlens) // self.a.minibatches
        # forward + backward, and the pi_old forward of the later mini-batches: of the trained rows, and of every row
        cost = lambda r: train_tflops(self.hf, seqlens[r]) + train_tflops(self.hf, seqlens[r & later]) / 3
        fwd, upd, every = train_tflops(self.hf, seqlens) / 3, cost(rows), cost(torch.ones_like(rows))
        teach = 0.0 if self.teacher is None else train_tflops(self.teacher_hf, seqlens) / 3
        gen, upd, skip, teach = all_sum(torch.tensor([fwd, upd, every - upd, teach], device="cuda")).tolist()
        total = gen + upd + teach
        for key, x in (("gen", gen), ("update_actor", upd), ("update_skipped", skip), ("teacher", teach), ("total", total)):
            self.flops[key] = self.flops.get(key, 0.0) + x  # a checkpoint from before update_skipped / teacher lacks it
        maskf = mask.float()
        if script is None:  # hit the response cap
            clipped = ~(tok == EOS).any(1)
        else:  # the sampled-token budget, or the context (prompt and every response token, the environment's too)
            clipped = (mask.sum(1) >= self.decoder.budget) | (
                plen.repeat_interleave(n) + (tok != self.hf["pad_token_id"]).sum(1) >= self.decoder.max_ctx)
        stats = all_mean(torch.stack([(ent * maskf).sum(), maskf.sum(), clipped.float().mean(),
                                      *(x.mean() for x in out.values())]))
        metrics.update({
            "actor/entropy": (stats[0] / stats[1]).item(), "actor/lr": self.opt.param_groups[0]["lr"],
            "response_length/mean": (stats[1] / len(tok)).item(),
            "response_length/clip_ratio": stats[2].item(),
            **{f"train/{k}": x.item() for k, x in zip(out, stats[3:])},
            **{f"groups/{k}": x.item() for k, x in zip(("all_zero", "all_one", "mixed"), all_mean(groups))},
            "timing_s/gen": t1 - t0, "timing_s/reward": t2 - t1, "timing_s/update_actor": t3 - t2,
            "tflops/gen": gen, "tflops/update_actor": upd, "tflops/update_skipped": skip, "tflops/teacher": teach,
            "tflops/total": total,
            **{f"tflops/cumulative_{k}": x for k, x in self.flops.items()},
            "training/global_step": self.step, "perf/max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2 ** 30})
        if self.loss() != "k1":
            metrics[f"distill/{self.loss()}"] = metrics["actor/pg_loss"]
            metrics["distill/off_policy"] = float(self.off_policy())
        elif self.teacher is not None:  # token means of k1 (its mean estimates KL(pi || pi_teacher)) and of the clipped tokens
            kl = all_mean(torch.stack([k1.sum(), (k1.abs() > K1_CLIP).float().sum()])) / stats[1]
            metrics.update({"distill/k1": kl[0].item(), "distill/k1_clipfrac": kl[1].item()})
        return metrics

    def stop_reason(self):
        """Why the run ends at its last validation, if it does: early_stop (rl.patience, or --patience, validations in a
        row without a new best) or collapse (--collapse F: COLLAPSE_VALS in a row below F x the record's first validation)."""
        if self.best["since_best"] >= self.r["patience"]:
            return "early_stop"
        if self.a.collapse and self.best.get("low", 0) >= COLLAPSE_VALS:
            return "collapse"

    def checkpoint(self, val_metrics):
        """Track the best validation (track; a new best's weights are saved to best_hf), save the training state; returns
        stop_reason()."""
        value, b = val_metrics[ES_METRIC], self.best  # every rank keeps the same record
        improved = track(b, self.step, value, self.flops["total"], self.a.collapse, self.r.get("tie_resets_patience"))
        rng, held = [None] * self.world, [None] * self.world
        dist.all_gather_object(rng, torch.cuda.get_rng_state())
        dist.all_gather_object(held, self.decoder.held)
        if self.rank == 0:
            meta = {**self.synth, "rl": {"base": self.a.base, "step": self.step, "metric": ES_METRIC, "value": value}}
            if improved:
                save_model(os.path.join(self.a.out, "best_hf"), self.params, self.hf, meta)
            if self.a.save_val_ckpts and self.step:  # every validation's weights, named by sampled rollouts
                save_model(os.path.join(self.a.out, "ckpts", f"r{self.step * self.a.batch * self.n:08d}"), self.params, self.hf, meta)
            write_json(os.path.join(self.a.out, "best.json"), b)
            atomic(self.ckpt, lambda tmp: torch.save({
                "params": {k: p.detach() for k, p in self.params.items()}, "opt": self.opt.state_dict(),
                "scaler": self.scaler.state_dict(), "rng": rng, "held": held, "step": self.step, "flops": self.flops, "best": b,
                "minibatches": self.a.minibatches, "lr": self.lr, "n": self.n, "teacher": self.a.teacher,
                "distill_loss": self.a.distill_loss, "off_policy_steps": self.a.off_policy_steps,
                "lr_decay": self.a.lr_decay, "batch": self.a.batch, "seed": self.a.seed,
                "warmup_updates": self.a.warmup_updates, "steps": self.a.steps, "keep_pad": self.a.pad == "keep",
                "pad": self.a.pad}, tmp))
        return self.stop_reason()

    def log(self, metrics):
        """The step's metrics to W&B and, as a row {"step", ...} of metrics.jsonl, to the run dir, which the pod mirrors
        to S3: a W&B upload can fail for good (2026-12-16: a run's steps after a resume never arrived)."""
        if self.rank == 0:
            append_jsonl(os.path.join(self.a.out, METRICS), {"step": self.step, **metrics})
        wandb.log(metrics, step=self.step)

    def run(self):
        r = self.r
        if not self.best["history"]:
            t = time.perf_counter()
            metrics = self.validate()
            metrics["timing_s/testing"] = time.perf_counter() - t
            self.checkpoint(metrics)
            self.log(metrics)
        stop = self.stop_reason()
        while self.step < self.a.steps and not stop:
            self.step += 1
            t = time.perf_counter()
            metrics = self.train_step()
            if self.step % r["test_freq"] == 0 or self.step == self.a.steps or self.step in self.val_at:
                tv = time.perf_counter()
                metrics.update(self.validate())
                metrics["timing_s/testing"] = time.perf_counter() - tv
                stop = self.checkpoint(metrics)
                metrics.update({f"early_stop/{k}": self.best[k] for k in ("best_value", "best_step", "since_best")})
                if self.rank == 0:
                    print(f"step {self.step} val {metrics[ES_METRIC]:.4f} best {self.best['best_value']:.4f} "
                          f"@{self.best['best_step']} step_s {time.perf_counter() - t:.3f}", flush=True)
            metrics["timing_s/step"] = time.perf_counter() - t
            self.log(metrics)
        if self.rank == 0:
            write_json(os.path.join(self.a.out, "COMPLETE.json"), {
                "reason": stop or "max_steps", "last_step": self.step, "best_step": self.best["best_step"],
                "best_value": self.best["best_value"], "metric": ES_METRIC, "flops_total_tflops": self.flops["total"]})
        wandb.finish()


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="model dir of the starting policy (tune.py's tune/<level>)")
    ap.add_argument("--data", required=True, help="the dataset dir it was trained on")
    ap.add_argument("--out", required=True, help="run dir: ckpt.pt, best.json, best_hf/, metrics.jsonl, COMPLETE.json")
    ap.add_argument("--batch", type=int, required=True, help="prompts per step (sampled; split into --minibatches)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--teacher", help="on-policy distillation from this model dir instead of GRPO (module docstring)")
    ap.add_argument("--distill-loss", choices=("k1", "rkl", "fkl"), default="k1",
                    help="--teacher's loss: the PG-k1 policy gradient, or the exact full-vocabulary reverse / forward KL "
                    "(module docstring)")
    ap.add_argument("--off-policy-steps", type=int, default=0,
                    help="rkl / fkl: sample the first this many steps' rollouts from the teacher (module docstring)")
    ap.add_argument("--gpus", type=int, default=1, help="data-parallel ranks (the visible GPUs)")
    ap.add_argument("--minibatches", type=int, default=1, help="optimizer steps per batch (it splits into this many)")
    ap.add_argument("--lr", type=float, help="instead of the config's rl.lr")
    ap.add_argument("--patience", type=int, help="instead of rl.patience: stop after this many validations without a new best")
    ap.add_argument("--n", type=int, help="instead of rl.n: samples per prompt (the GRPO group)")
    ap.add_argument("--micro", type=int, help="instead of rl.micro[...]: samples per update micro-batch")
    ap.add_argument("--val-rollouts", type=int, help="instead of rl.test_freq: validate every this many sampled rollouts "
                    "(a multiple of batch x n)")
    ap.add_argument("--val-at", type=int, nargs="*", default=[], help="also validate at these sampled-rollout counts "
                    "(multiples of batch x n)")
    ap.add_argument("--warmup-updates", type=int, help="instead of rl.warmup steps: ramp the lr linearly over this many "
                    "optimizer updates (0: no warmup)")
    ap.add_argument("--lr-decay", type=float, help="with --warmup-updates: after the warmup, a cosine decay of the lr to this "
                    "fraction of it at --steps (module docstring)")
    ap.add_argument("--val-n", type=int, help="instead of rl.val_n: samples per validation puzzle")
    ap.add_argument("--save-val-ckpts", action="store_true", help="keep the weights of every validation in ckpts/r<rollouts>/")
    ap.add_argument("--reward", default="score", help="the judge's outcome to train on (default: its score; chess: strict "
                    "is the score, the solution's moves in the SFT traces' layout, tasks.Chess.well_formed, and lenient the "
                    "released reward). Validation and selection are on the score")
    ap.add_argument("--collapse", type=float, help=f"stop after {COLLAPSE_VALS} validations in a row below this fraction "
                    "of the first validation's score")
    ap.add_argument("--pad", choices=PAD_MODES, help="scripted rollouts (chess, whose pad is its <bos>, id 0): what a "
                    "sampled pad does. end (the default where rollouts follow a script, user 2026-12-18): it is a trained "
                    "token and ends the row, as <eos> does, so the response earns nothing. keep: a trained token and the "
                    "row goes on (the reruns of 2026-12-16 and 17). drop: it ends the row outside the loss, an ending "
                    "nothing penalises, which RL runs learned to take mid-thought (every run before). A response with a "
                    "sampled pad is not well-formed. To resume or repeat a run, give its own")
    ap.add_argument("--keep-pad", action="store_true", help="--pad keep (the flag of the reruns' plans)")
    ap.add_argument("--decode-mem-gb", type=float, help="instead of decode.mem_gb: the sampler's KV-cache budget per chunk")
    ap.add_argument("--fast", action="store_true", help="--decode-rows --decode-kernel --sort-rows --fast-ops")
    ap.add_argument("--decode-rows", action="store_true", help="the sampler's row layout: finished rows leave one by one")
    ap.add_argument("--decode-admit", type=int, help="the response width at which a chunk's prompts must fit in the "
                    "sampler's memory (default: the first 256 slots, the later prompts moved to host memory as they grow; "
                    "with --decode-rows, what the last chunk's rows held)")
    ap.add_argument("--decode-kernel", action="store_true", help="the sampler reads the rows' caches with attn.read")
    ap.add_argument("--sort-rows", action="store_true", help="update micro-batches of rows of like context length")
    ap.add_argument("--fast-ops", action="store_true", help="the update's norms, rotations and MLP gates by ops' kernels")
    ap.add_argument("--wandb-project", required=True)
    ap.add_argument("--wandb-id", required=True)
    return ap


def worker(rank, a, store, fn):
    """Rank `rank` of a.gpus (a process per GPU; NCCL over the file store): fn(a)."""
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", store=dist.FileStore(store, a.gpus), rank=rank, world_size=a.gpus, device_id=torch.device("cuda", rank))
    fn(a)
    dist.destroy_process_group()


def launch(a, fn):
    """fn(a) on a.gpus ranks."""
    os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")  # one machine: bootstrap over loopback (pods' eth0 is IPv6-only)
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")  # through host memory: works under MPS; the gradients are a few MB
    with tempfile.TemporaryDirectory() as d:
        mp.start_processes(worker, args=(a, os.path.join(d, "store"), fn), nprocs=a.gpus, start_method="spawn")


def train(a):
    Trainer(a).run()


if __name__ == "__main__":
    launch(parser().parse_args(), train)
