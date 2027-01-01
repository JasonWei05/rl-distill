"""Off-policy forward-KL distillation on teacher traces (fkl_traces.py): KL(teacher || student) over the full vocabulary
at every sampled token of the teacher's responses.

- The student starts from an HF model directory (--student). The teacher (--teacher, the model that wrote the traces)
  runs on each batch for its full next-token distributions, so the traces hold only tokens.
- Loss: sum_v p_T(v) (log p_T(v) - log p_S(v)) at the trained tokens (the sampled response tokens, not the
  environment's: sft.py's mask), averaged over the batch's trained tokens. bf16 forwards, fp32 log-softmax.
- One pass over train.npy in a fixed shuffled order, --batch traces per step (sft.Batches), --chunk rows per forward;
  --epochs allows more passes, each in its own shuffled order (the default 1 refuses a run longer than one pass).
  fp32 weights, AdamW (0.9, 0.95), weight decay --weight-decay (0.01) off the norms, grad-norm clip 1.0; lr: linear
  warmup over --warmup steps, then cosine to --min-lr-frac x --lr at the last step. At 0.01 a long run at a
  pretraining-size rate grows every weight matrix (8,000 steps at twice the pretraining rate: about 1.7x, and the
  residual stream with it, past fp16's range for the 500-token 50m; 2026-12-21): pretraining's 0.1 holds them.
- At step 0, every --val-every steps and at the --val-at steps, per band of val.npy: the forward KL, the student's NLL
  of the teacher's tokens and the share of tokens where both models' most likely token agree (val.jsonl, W&B val/*).
  Weights every --save-every steps and at the last (ckpt/<step>.safetensors; run.json holds the HF config, as
  eval.py --run and fkl_eval.py --run read it).

    python fkl.py --traces <dir> --teacher <model dir> --student <model dir> --lr 4e-3 --out <run dir> \
        --wandb-project synth-chess-fkl --wandb-id <name>

drivers/fkl_local.py lists the commands of the runs behind chess/bases/fkl20m_{50m,100m,200m}_5B.
"""

import argparse

import torch

from data import Dataset, same_build
from model import Qwen2, load_model
from sft import Batches, joined
from supervised import Supervised
from tasks import ENV, PAD


def trained(ids, plen):
    """The tokens of joined rows ids (B, T) that are trained, as targets of positions 0..T-2: the sampled response
    tokens (after the prompt, not pad, not the environment's)."""
    target = ids[:, 1:]
    after_prompt = torch.arange(1, ids.shape[1], device=ids.device) >= plen[:, None]
    return after_prompt & (target != PAD) & (target < ENV)


def next_token_logprobs(model, w, tokens):
    """log p (fp32, (B, T - 1, V)) of the token after each of positions 0..T-2."""
    hidden = model.forward(w, tokens[:, :-1], torch.arange(tokens.shape[1] - 1, device=tokens.device), model.causal())
    return model.logits(w, hidden).float().log_softmax(-1)


class FKL(Supervised):
    def __init__(self, a):
        self.traces = Dataset(a.traces)
        cfg, self.task = self.traces.cfg, self.traces.task
        hf, synth, init = load_model(a.student)
        teacher_hf, teacher_synth, teacher_w = load_model(a.teacher)
        assert same_build(synth["config"], cfg) and same_build(teacher_synth["config"], cfg), "trained on another config"
        assert hf["vocab_size"] == teacher_hf["vocab_size"]
        self.teacher, self.teacher_w = Qwen2(teacher_hf), {k: v.bfloat16() for k, v in teacher_w.items()}
        s = {"lr": a.lr, "warmup": a.warmup, "decay_steps": a.steps, "min_lr": a.min_lr_frac * a.lr, "max_steps": a.steps,
             "batch": a.batch, "weight_decay": a.weight_decay, "decay_norms": False, "log_every": 10, "save_every": a.save_every}
        meta = {"config": cfg, "hf": hf, "student": a.student, "teacher": a.teacher, "traces": a.traces, "settings": s}
        super().__init__(a, hf, init, s, meta, ("val",))
        self.slot, self.loss = self.task.slot, torch.compile(self._loss)
        val = self.traces.split("val")
        # a band's last chunk ends with the band (until 2026-12-18 it ran on into the next band's rows: with 300 rows a
        # band, 4 at --chunk 8 and 12 at 16 were counted in two bands' val.jsonl columns)
        self.val = {band: [tuple(torch.from_numpy(x).cuda().long()
                                 for x in joined(val[j:min(j + a.chunk, i + n)], self.slot, self.traces.prompt_len))
                           for j in range(i, i + n, a.chunk)]
                    for band, (i, n) in self.traces.meta["splits"]["val"]["groups"].items()}

    def same_run(self, saved):
        return saved["settings"] == self.s and (saved["student"], saved["teacher"], saved["traces"]) == \
            (self.a.student, self.a.teacher, self.a.traces)

    def batches(self, first):
        return Batches(self.traces.split("train"), self.traces.prompt_len, self.a.batch, self.a.seed, first, slot=self.slot)

    def _loss(self, params, ids, plen):
        """The summed forward KL of the trained tokens of joined rows ids with prompt lengths plen."""
        tokens = ids % ENV
        log_s = next_token_logprobs(self.model, {k: p.bfloat16() for k, p in params.items()}, tokens)
        log_t = next_token_logprobs(self.teacher, self.teacher_w, tokens)
        kl = (log_t.exp() * (log_t - log_s)).sum(-1)
        return (kl * trained(ids, plen)).sum()

    def backward(self, batch):
        ids, plen = batch
        count = trained(ids, plen).sum()
        total = 0.0
        for i in range(0, len(ids), self.a.chunk):
            loss = self.loss(self.params, ids[i:i + self.a.chunk], plen[i:i + self.a.chunk]) / count
            loss.backward()
            total += loss.detach()
        return total, int(count)

    @torch.no_grad()
    def val_stats(self, w, ids, plen):
        """Sums over the trained tokens of the forward KL, the student's NLL of the teacher's tokens and the top-token
        agreements, and their count (student weights w)."""
        tokens = ids % ENV
        log_s = next_token_logprobs(self.model, w, tokens)
        log_t = next_token_logprobs(self.teacher, self.teacher_w, tokens)
        mask = trained(ids, plen)
        kl = (log_t.exp() * (log_t - log_s)).sum(-1)
        nll = -log_s.gather(-1, tokens[:, 1:, None]).squeeze(-1)
        agree = (log_s.argmax(-1) == log_t.argmax(-1)).float()
        return torch.stack([(x * mask).sum() for x in (kl, nll, agree)] + [mask.sum().float()])

    def evaluate(self):
        due = self.step % self.a.val_every == 0 or self.step in self.a.val_at or self.step == self.s["max_steps"]
        if not due:
            return
        w, row, totals = {k: p.detach().bfloat16() for k, p in self.params.items()}, {"step": self.step}, 0
        for band, chunks in self.val.items():
            sums = sum(self.val_stats(w, *c) for c in chunks)
            totals = totals + sums
            row.update({f"{name}_{band}": (x / sums[3]).item() for name, x in zip(("fkl", "nll", "agree"), sums[:3])})
        row.update({name: (x / totals[3]).item() for name, x in zip(("fkl", "nll", "agree"), totals[:3])})
        self.record("val", row)
        print(f"step {self.step} val fkl {row['fkl']:.4f} nll {row['nll']:.4f} agree {row['agree']:.4f}", flush=True)


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", required=True, help="fkl_traces.py output dir")
    ap.add_argument("--teacher", required=True, help="model dir of the traces' teacher")
    ap.add_argument("--student", required=True, help="model dir the student starts from")
    ap.add_argument("--lr", type=float, required=True, help="peak learning rate")
    ap.add_argument("--min-lr-frac", type=float, default=0.1, help="the cosine's final lr, as a fraction of --lr")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW's, not on the norm weights (pretraining's is 0.1)")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64, help="traces per step")
    ap.add_argument("--chunk", type=int, default=8, help="rows per forward")
    ap.add_argument("--seed", type=int, default=0, help="the data order")
    ap.add_argument("--epochs", type=int, default=1, help="passes over the traces that --steps may take (each reshuffled)")
    ap.add_argument("--val-every", type=int, default=25)
    ap.add_argument("--val-at", type=int, nargs="*", default=[], help="also validate at these steps")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--out", required=True, help="run dir")
    ap.add_argument("--wandb-project", required=True)
    ap.add_argument("--wandb-id", required=True)
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    assert a.epochs * (len(Dataset(a.traces).split("train")) // a.batch) >= a.steps, "more steps than --epochs passes over the traces"
    FKL(a).run()
