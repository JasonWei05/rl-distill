"""Pretraining from scratch on a corpus of games (corpus.py): next-token prediction on every token of every game; one
model size, token budget, peak lr and init seed per run.

- Model: ARCH[size] with HF initialization from --seed, over the corpus's vocabulary and context.
- Data: one pass over the corpus in a fixed order: part k's games in a permutation drawn from (data_seed, k), the parts
  in order. Step s trains on the games that begin in its pretrain.step_tokens tokens of that order, packed whole into
  pretrain.batch rows of pretrain.context tokens (corpus.packed): every row starts at a game's <bos>, its games sit back
  to back, <pad> (the <bos> id) fills the rest. So every run reads a prefix of the same sequence of batches, whatever
  its budget and however many parts the corpus has. A game over the context loses its end.
- Loss: the mean cross entropy of every token after its game's <bos> (a <bos> or <pad> is never a target), with the
  ordinary causal attention over the row.
- Steps: --tokens // the tokens a step counts: its games' pretrain.step_tokens, or with pretrain.count "positions" every
  position of its rows (batch x context, the padding included: what the model computes on).
- lr: a linear rise to --lr over pretrain.warmup of the steps (or over pretrain.warmup_steps steps), then a cosine to
  pretrain.min_lr x --lr at the last step; with pretrain.decay instead the peak until the last `decay` of the steps,
  which fall linearly to pretrain.min_lr x --lr (supervised.wsd_lr).
- AdamW (0.9, 0.95), weight decay pretrain.weight_decay (not on the norms), grad-norm clip 1.0. fp32 master weights,
  bf16 compute (the forward is compiled), --chunk rows per forward (gradient accumulation: the same update for any
  chunk). On several visible GPUs, data parallel: one process per GPU, each taking its share of every batch's rows
  (supervised.py), the same updates. CUDA_VISIBLE_DEVICES names the GPUs (pack.py sets a job's; required, so that a run
  by hand does not take every GPU of a machine).
- The validation loss (the same loss over the corpus's validation games, packed likewise) before the first step, every
  pretrain.val_every steps and at the last (val.jsonl); a checkpoint at step 0, every 1 / pretrain.saves of the steps
  and at the last, and with --state-minutes the resumable state alone that often in between (supervised.py: a
  preempted run resumes from it). export.py turns a checkpoint into an HF model directory (sft.py --init).

    CUDA_VISIBLE_DEVICES=0 python pretrain.py --data /tmp/synth/data/chess_pretrain --size 100m --tokens 1e9 --lr 1e-3 --seed 0 --chunk 32 \
        --out /tmp/synth/runs/chess_pretrain/pretrain/100m_1B_lr0.001_s0 --wandb-project synth-chess-pretrain --wandb-id x
"""

import argparse
import os
import socket

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from corpus import Corpus, games, packed
from model import hf_config, init_weights
from supervised import Prefetch, Supervised, all_sum, rank, world


def run_name(size, tokens, lr, seed):
    return f"{size}_{tokens / 1e9:g}B_lr{lr:g}_s{seed}"


def nll(model, params, x, pad):
    """The summed cross entropy of the next token at every position of rows x (N, T) of games whose next token is not
    <pad> (a game's <bos> has that id): bf16 forward, fp32 log-softmax."""
    w = {k: p.bfloat16() for k, p in params.items()}
    hidden = model.forward(w, x, torch.arange(x.shape[1], device=x.device), model.causal())
    target = F.pad(x[:, 1:], (0, 1), value=pad)
    return F.cross_entropy(model.logits(w, hidden).float().flatten(0, 1), target.flatten(), ignore_index=pad, reduction="sum")


class Games(Prefetch):
    """Training batches (step 1, 2, ...) in the corpus's fixed order, as pinned uint8 (batch, context) rows of games."""

    def __init__(self, corpus, first_step):
        p = corpus.cfg["pretrain"]
        self.parts, self.bos = corpus.parts, corpus.cfg["corpus"]["bos"]
        self.batch, self.context, self.step_tokens, self.seed = p["batch"], p["context"], p["step_tokens"], p["data_seed"]
        self.ends = np.cumsum(corpus.meta["parts"])  # the tokens up to and including each part
        self.memo = (None, None)
        super().__init__(first_step)

    def order(self, k):
        """Part k's games in its permutation: their starts, lengths and the place in the corpus order each begins at
        (memoized: the batches walk the parts in order)."""
        part, order = self.memo
        if part != k:
            starts, lens = games(self.parts[k], self.bos)
            perm = np.random.default_rng([self.seed, k]).permutation(len(starts))
            starts, lens = starts[perm], lens[perm]
            order = (starts, lens, (self.ends[k - 1] if k else 0) + np.cumsum(lens) - lens)
            self.memo = (k, order)
        return order

    def index(self, step):
        """A step's games, in the corpus order: (part, start, length) of each."""
        lo, hi = (step - 1) * self.step_tokens, step * self.step_tokens
        out = []
        for k in range(np.searchsorted(self.ends, lo, side="right"), np.searchsorted(self.ends, hi - 1, side="right") + 1):
            starts, lens, at = self.order(k)
            i, j = np.searchsorted(at, [lo, hi])
            out += [(k, start, n) for start, n in zip(starts[i:j], lens[i:j])]
        return out

    def make(self, step):
        seqs = [self.parts[k][start:start + min(n, self.context)] for k, start, n in self.index(step)]
        return torch.from_numpy(packed(seqs, self.context, self.batch, self.bos)).pin_memory()


class Pretrain(Supervised):
    def __init__(self, a):
        self.corpus = Corpus(a.data)
        cfg = self.corpus.cfg
        c, p = cfg["corpus"], cfg["pretrain"]
        self.context, self.pad = p["context"], c["bos"]
        self.count = p["batch"] * p["context"] if p.get("count") == "positions" else p["step_tokens"]  # a step's tokens
        steps = int(a.tokens) // self.count
        have = sum(self.corpus.meta["parts"])
        assert 2 <= steps and steps * p["step_tokens"] <= have, \
            f"{steps} steps of {p['step_tokens']} tokens of games; the corpus holds {have} (corpus.py --parts builds more)"
        warmup = p["warmup_steps"] if "warmup_steps" in p else max(1, round(p["warmup"] * steps))
        s = {"lr": a.lr, "min_lr": p["min_lr"] * a.lr, "warmup": warmup, "decay_steps": steps,
             "max_steps": steps, "weight_decay": p["weight_decay"], "decay_norms": False, "log_every": p["log_every"],
             "val_every": p["val_every"], "save_every": -(-steps // p["saves"]),  # a save every 1 / saves of the steps
             **({"state_minutes": a.state_minutes} if a.state_minutes else {})}
        if "decay" in p:
            s["decay_from"] = steps - round(p["decay"] * steps)
            assert warmup <= s["decay_from"], f"{steps} steps: the {warmup}-step warmup runs into the decay from step {s['decay_from']}"
        hf = hf_config(a.size, c["vocab"], self.context, bos=c["bos"], eos=c["eos"], pad=None)
        meta = {"config": {k: cfg[k] for k in ("name", "corpus", "pretrain")}, "size": a.size, "tokens": int(a.tokens),
                "lr": a.lr, "seed": a.seed, "hf": hf}
        super().__init__(a, hf, init_weights(hf, a.seed), s, meta, ("val",))
        self.chunk = a.chunk or p["batch"] // world()
        assert p["batch"] % (self.chunk * world()) == 0, (p["batch"], self.chunk, world())
        self.loss = torch.compile(lambda params, x: nll(self.model, params, x, self.pad))
        starts, lens = games(self.corpus.val, self.pad)
        val = packed([self.corpus.val[i:i + min(n, self.context)] for i, n in zip(starts, lens)], self.context, len(starts), self.pad)
        self.val = torch.from_numpy(val[(val != self.pad).any(1)]).cuda()  # the rows the games fill

    def same_run(self, saved):
        return saved == self.meta

    def batches(self, first):
        return Games(self.corpus, first)

    def targets(self, x):
        return (x[:, 1:] != self.pad).sum()

    def backward(self, x):
        """Backward of the batch's mean token loss, `chunk` rows at a time (this process's share of the rows); returns the
        batch's loss."""
        targets, total = self.targets(x), torch.zeros((), device=x.device)
        x = x[rank() * len(x) // world():(rank() + 1) * len(x) // world()]
        for i in range(0, len(x), self.chunk):
            loss = self.loss(self.params, x[i:i + self.chunk]) / targets
            loss.backward()
            total += loss.detach()
        return all_sum(total), self.count

    @torch.no_grad()
    def val_loss(self):
        val = self.val[rank()::world()]
        sums = [self.loss(self.params, val[i:i + self.chunk].long()) for i in range(0, len(val), self.chunk)]
        return (all_sum(torch.stack(sums).sum()) / self.targets(self.val)).item()

    def evaluate(self):
        s = self.s
        if self.step % s["val_every"] == 0 or self.step == s["max_steps"]:
            self.record("val", {"step": self.step, "tokens": self.step * self.count, "val_loss": self.val_loss()})


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="corpus dir (corpus.py)")
    ap.add_argument("--size", required=True, help="model size, a key of model.ARCH")
    ap.add_argument("--tokens", type=float, required=True, help="the token budget")
    ap.add_argument("--lr", type=float, required=True, help="the peak learning rate")
    ap.add_argument("--seed", type=int, required=True, help="init seed")
    ap.add_argument("--chunk", type=int, help="rows per forward (default: the whole batch)")
    ap.add_argument("--state-minutes", type=float, help="also save the resumable state this often between checkpoints")
    ap.add_argument("--out", required=True, help="run dir")
    ap.add_argument("--wandb-project", required=True)
    ap.add_argument("--wandb-id", required=True)
    return ap


def worker(r, n, port, a):
    """One data-parallel process (single node: NCCL over the loopback)."""
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), NCCL_SOCKET_IFNAME="lo")
    torch.cuda.set_device(r)
    dist.init_process_group("nccl", rank=r, world_size=n, device_id=torch.device("cuda", r))
    try:
        Pretrain(a).run()
    finally:
        dist.destroy_process_group()


def main(argv=None):
    a = parser().parse_args(argv)
    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "set CUDA_VISIBLE_DEVICES: pretrain.py runs a process on every visible GPU"
    n = torch.cuda.device_count()
    if n > 1:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        torch.multiprocessing.spawn(worker, args=(n, port, a), nprocs=n)
    else:
        Pretrain(a).run()


if __name__ == "__main__":
    main()
