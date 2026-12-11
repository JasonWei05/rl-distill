"""What the supervised trainers (sft.py, pretrain.py) share: batches made in the background, the optimizer and its lr
schedule, and a resumable run (checkpoints, the training state, records, logging, the step loop).

A run dir holds run.json (what the run is), ckpt/<step>.safetensors (the fp32 weights, every save_every steps and at the
last), state.pt (the weights, optimizer, step and records of the last save: a relaunch resumes from it; with
state_minutes also written between checkpoints, so a preempted run loses minutes), <record>.jsonl (a record's rows so
far, e.g. the validation losses) and, once the run has finished, DONE.

Data parallel (pretrain.py on several GPUs, one process each under torch.distributed): every process holds the same
weights and optimizer state; the subclass's backward takes its share of the batch and returns the whole batch's loss
(summed across processes); the gradients are summed before the clip, so every process makes the same update as one
process on the whole batch would. Rank 0 alone writes files, prints and logs to W&B.
"""

import json
import math
import os
import queue
import threading
import time

import torch
import torch.distributed as dist
import wandb
from safetensors.torch import save_file

from files import atomic, write_json
from model import Qwen2


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def all_sum(x):
    """x summed across the processes (x itself on one)."""
    if world() > 1:
        dist.all_reduce(x)
    return x


class Prefetch:
    """The batches of steps first, first + 1, ... made by a background thread. A subclass gives make(step): the step's
    batch as a pinned tensor, or a tuple of them."""

    def __init__(self, first, depth=4):
        self.q = queue.Queue(depth)
        threading.Thread(target=self._fill, args=(first,), daemon=True).start()

    def _fill(self, step):
        try:
            while True:
                self.q.put(self.make(step))
                step += 1
        except Exception as e:  # handed to the trainer, which raises it (a dead thread would hang next() instead)
            self.q.put(e)

    def next(self):
        """The next step's batch on the GPU (int64)."""
        x = self.q.get()
        if isinstance(x, Exception):
            raise x
        gpu = lambda y: y.cuda(non_blocking=True).long()
        return tuple(map(gpu, x)) if isinstance(x, tuple) else gpu(x)


def cosine_lr(step, lr, warmup, decay_steps, min_lr):
    """The lr of the step after `step` steps: linear warmup over `warmup` steps, then cosine to min_lr at decay_steps
    (min_lr from there on)."""
    if step < warmup:
        return lr * (step + 1) / warmup
    p = min(1.0, (step - warmup) / (decay_steps - warmup))
    return min_lr + (lr - min_lr) * 0.5 * (1 + math.cos(math.pi * p))


def wsd_lr(step, lr, warmup, decay_from, decay_steps, min_lr):
    """The lr of the step after `step` steps: linear warmup over `warmup` steps, the peak through step decay_from, then
    linear to min_lr at step decay_steps."""
    if step < warmup:
        return lr * (step + 1) / warmup
    if step < decay_from:
        return lr
    return lr + (min_lr - lr) * min(1.0, (step + 1 - decay_from) / (decay_steps - decay_from))


def adamw(params, lr, weight_decay, decay_norms):
    """AdamW (0.9, 0.95) on a dict of weights; decay_norms False: no weight decay on the norm weights."""
    groups = params.values() if decay_norms else [
        {"params": [p for k, p in params.items() if "norm" not in k]},
        {"params": [p for k, p in params.items() if "norm" in k], "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay, fused=True)


class Supervised:
    """A resumable run of AdamW steps (grad-norm clip 1.0) on the fp32 weights of a model.

    Built from the run's arguments a (out: the run dir; wandb_project, wandb_id), the model's HF config and initial
    weights, the settings s, what the run is (meta: its run.json) and the names of its records.
    Settings (read as the run goes, so a resumed run may change when it stops): lr, max_steps, log_every, save_every;
    optional warmup + decay_steps + min_lr (cosine_lr, or with decay_from wsd_lr; else a constant lr), weight_decay
    (0.01), decay_norms (true), state_minutes (the state alone is saved once this long has passed since the last save).
    Records are lists of JSON rows, kept in the state and written whole to <name>.jsonl.
    A subclass gives:
      same_run(saved)   whether a saved run.json is this run (a resume of anything else is refused)
      batches(first)    a Prefetch of the batches from step `first`
      backward(batch)   backpropagates the batch's loss; returns it and the batch's token count
      evaluate()        records what is due at self.step (also called once at step 0)
      stopped()         why to stop before max_steps, if it should (the DONE reason)
    A run whose logged loss is not finite stops there (DONE reason "diverged").
    """

    def __init__(self, a, hf, init, s, meta, records):
        self.a, self.out, self.hf, self.s, self.meta = a, a.out, hf, s, meta
        self.model = Qwen2(hf)
        self.ckpt_dir, self.state_path = os.path.join(a.out, "ckpt"), os.path.join(a.out, "state.pt")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.params = {k: v.cuda().requires_grad_() for k, v in init.items()}
        self.opt = adamw(self.params, s["lr"], s.get("weight_decay", 0.01), s.get("decay_norms", True))
        self.step, self.records = 0, {name: [] for name in records}
        self.fresh = not os.path.exists(self.state_path)
        if not self.fresh:
            st = torch.load(self.state_path, map_location="cpu")  # every rank reads it; load_state_dict moves the optimizer's to its GPU
            assert self.same_run(st["run"]), "resuming another run"
            with torch.no_grad():
                for k, p in self.params.items():
                    p.copy_(st["params"][k])
            self.opt.load_state_dict(st["opt"])
            self.step = st["step"]
            self.records = {name: st.get(f"{name}s", []) for name in records}
        self.lead = rank() == 0
        if self.lead:
            # a relaunch restores the run dir from S3, which can hold checkpoints and records of the lost steps past the state
            for name in os.listdir(self.ckpt_dir):
                if int(name.split(".")[0]) > self.step:
                    os.remove(os.path.join(self.ckpt_dir, name))
            for name in records:
                if os.path.exists(self.record_path(name)):
                    self.write_record(name)
            write_json(os.path.join(a.out, "run.json"), meta)
        wandb.init(project=a.wandb_project, id=a.wandb_id, name=a.wandb_id, resume="allow", dir=a.out, config={**vars(a), **meta},
                   mode=None if self.lead else "disabled")

    def stopped(self):
        return None

    def lr(self):
        """The next step's lr."""
        s = self.s
        if "decay_from" in s:
            return wsd_lr(self.step, s["lr"], s["warmup"], s["decay_from"], s["decay_steps"], s["min_lr"])
        return cosine_lr(self.step, s["lr"], s["warmup"], s["decay_steps"], s["min_lr"]) if "warmup" in s else s["lr"]

    def record_path(self, name):
        return os.path.join(self.out, f"{name}.jsonl")

    def write_record(self, name):
        def write(tmp):
            with open(tmp, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in self.records[name])
        atomic(self.record_path(name), write)

    def record(self, name, row):
        """Append a row to a record; W&B gets its fields as <name>/<field> (a field's own <name>_ prefix dropped)."""
        self.records[name].append(row)
        if self.lead:
            wandb.log({f"{name}/{k.removeprefix(name + '_')}": v for k, v in row.items() if k != "step"}, step=self.step)
            self.write_record(name)

    def save(self, checkpoint=True):
        """The resumable state and, unless only it is wanted, the step's checkpoint (rank 0)."""
        if not self.lead:
            return
        weights = {k: p.detach().cpu() for k, p in self.params.items()}
        if checkpoint:
            atomic(os.path.join(self.ckpt_dir, f"{self.step}.safetensors"), lambda tmp: save_file(weights, tmp))
        state = {"run": self.meta, "params": weights, "opt": self.opt.state_dict(), "step": self.step,
                 **{f"{name}s": rows for name, rows in self.records.items()}}
        atomic(self.state_path, lambda tmp: torch.save(state, tmp))

    def train_step(self, batch):
        """One optimizer step on a batch; returns its loss, its gradient norm (before the clip) and its token count."""
        for group in self.opt.param_groups:
            group["lr"] = self.lr()
        loss, tokens = self.backward(batch)
        if world() > 1:  # each process's gradient is its rows' share of the batch's mean loss: their sum is the batch's
            grads = [p.grad for p in self.params.values()]
            flat = all_sum(torch._utils._flatten_dense_tensors(grads))
            for g, f in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
                g.copy_(f)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params.values(), 1.0)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.step += 1
        return loss, grad_norm, tokens

    def run(self):
        s = self.s
        if self.fresh:
            self.evaluate()
            self.save()
        batches = self.batches(self.step + 1)
        t0, tokens, reason = time.perf_counter(), 0, None
        saved = t0
        while self.step < s["max_steps"] and not (reason := self.stopped()):
            loss, grad_norm, n = self.train_step(batches.next())
            tokens += n
            if self.step % s["log_every"] == 0:
                dt = time.perf_counter() - t0
                m = {"train/loss": loss.item(), "train/grad_norm": grad_norm.item(), "train/lr": self.opt.param_groups[0]["lr"],
                     "perf/steps_per_s": s["log_every"] / dt,
                     "perf/tokens_per_s": tokens / dt, "perf/max_memory_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
                if self.lead:
                    wandb.log(m, step=self.step)
                    print(f"step {self.step} " + " ".join(f"{k.split('/')[1]} {v:.4g}" for k, v in m.items()), flush=True)
                t0, tokens = time.perf_counter(), 0
                if not math.isfinite(m["train/loss"]):  # it never recovers
                    reason = "diverged"
                    break
            t = time.perf_counter()
            self.evaluate()
            due = self.step % s["save_every"] == 0 or self.step == s["max_steps"]
            if due or time.perf_counter() - saved > 60 * s.get("state_minutes", math.inf):
                self.save(checkpoint=due)
                saved = time.perf_counter()
            t0 += time.perf_counter() - t  # perf/* time the training steps only
        if self.lead:
            write_json(os.path.join(self.out, "DONE"), {"step": self.step, "reason": reason or "max_steps"})
        wandb.finish()
