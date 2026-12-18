"""sft.py's trained tokens of joined (chess) rows, around a stand-in model: the response after the prompt without the
environment's tokens, and with sft.eos_loss false without the <eos> that ends the trace."""

import math
import types

import torch

import sft
from tasks import ENV, Chess

V = len(Chess.WORDS)
CALL, EOS = Chess.WORDS.index("<call_env>"), Chess.EOS


class Uniform:
    """Every next token equally likely: a trained token costs log V."""

    def causal(self):
        return None

    def forward(self, w, tok, pos, mask):
        return torch.zeros(*tok.shape, 4)

    def logits(self, w, hidden):
        return torch.zeros(*hidden.shape[:2], V)


def counts(rows, plen, eos_loss):
    me = types.SimpleNamespace(s={"dtype": "float32"}, model=Uniform(), eos_loss=eos_loss, task=Chess)
    nll, count = sft.SFT._loss_joined(me, {}, torch.tensor(rows), torch.tensor(plen))
    assert torch.allclose(nll, count * math.log(V))
    return count.tolist()


def test_the_trace_end_is_a_target_only_with_eos_loss():
    """A row is prompt | response | pad. Trained: the response's own tokens (not the opponent's reply, + ENV; not the
    pad), the final <eos> among them unless sft.eos_loss is false. The second row is a released answer of a puzzle with
    more than 4 solver moves: it stops after a reply, so its <eos> is the target at a position RL samples from."""
    full = [0, 5, 80, 81, 9, 20, CALL, 10 + ENV, 30 + ENV, 9, 40, CALL, EOS, 0, 0, 0]   # ... m <call_env> <eos>
    cut = [0, 5, 6, 80, 81, 9, 20, CALL, 10 + ENV, 30 + ENV, EOS, 0, 0, 0, 0, 0]        # ... <call_env> reply <eos>
    assert counts([full, cut], [3, 4], True) == [8, 5]
    assert counts([full, cut], [3, 4], False) == [7, 4]
