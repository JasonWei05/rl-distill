"""fastrl --keep-pad (model.Decoder keep_pad) on chess rows: a sampled pad (the chess <bos>, id 0) is a kept, trained
token and the row goes on, instead of ending the row outside the loss. The decoder test needs a built chess dataset with
an rl split and a chess checkpoint (CHESS_DATA, CHESS_MODEL: the devbox copies; skipped without them) and one GPU."""

import os

import pytest
import torch

import fastrl
from conftest import gpus
from data import Dataset
from model import Decoder, Qwen2, half, load_model, sampled_mask
from tasks import ENV, KEPT, Chess
from test_core_fastrl import RL, flags, saved

DATA = os.environ.get("CHESS_DATA", "/tmp/jw_chess/data/chess")
MODEL = os.environ.get("CHESS_MODEL", "/tmp/jw_chess/hf/Chess-SFT-Models/model_20m_16B")
CALL, EOS, BUDGET, CTX = 84, 1, 300, 3072


def test_keep_pad_is_a_flag_a_resumed_run_repeats():
    """--keep-pad is off by default; a checkpoint saves it, and one from before the flag ran without it."""
    assert not flags().keep_pad
    a = fastrl.parser().parse_args(["--base", "b", "--data", "d", "--out", "o", "--batch", "64", "--seed", "0", "--steps", "1", "--keep-pad",
                                    "--wandb-project", "p", "--wandb-id", "i"])
    assert a.keep_pad
    off, on = flags(), flags(keep_pad=True)
    before = saved(off, 8e-5, 8, ("minibatches", "lr", "n"))
    assert fastrl.resume_mismatch(before, off, 8e-5, 8, RL) == [] and fastrl.resume_mismatch(before, on, 8e-5, 8, RL) == ["keep_pad"]
    assert fastrl.resume_mismatch({**before, "keep_pad": True}, on, 8e-5, 8, RL) == []
    assert fastrl.resume_mismatch({**before, "keep_pad": True}, off, 8e-5, 8, RL) == ["keep_pad"]


def test_a_response_with_a_kept_pad_is_not_well_formed():
    """decode drops a kept pad as it drops <bos>, so the score reads the same moves; well_formed (--reward strict) is
    false for it."""
    task = Chess(832, bos=True)
    move = [7, 57, 51]  # N g1 f3
    resp = move + [task.T_END] + move + [task.CALL]
    assert task.well_formed(resp)
    for at in (0, 2, 4, 6, len(resp)):
        bad = resp[:at] + [task.PAD + KEPT] + resp[at:]
        assert not task.well_formed(bad) and task.decode(bad) == task.decode(resp)


def walk(row, lp, replies, H):
    """A decoded row's sampled tokens, its calls and the index after its last token; the replies after its calls are the
    script's (+ ENV, log-prob 0) and nothing follows its end."""
    j, calls, live = 0, 0, []
    while j < len(row) and row[j]:
        t = row[j]
        assert (t < ENV or t == KEPT) and lp[j] <= 0, (j, t)
        live.append(t)
        j += 1
        if t == CALL:
            calls += 1
            if calls == H:
                break
            assert row[j:j + len(replies[calls - 1])] == [x + ENV for x in replies[calls - 1]]
            assert (lp[j:j + len(replies[calls - 1])] == 0).all()
            j += len(replies[calls - 1])
        elif t == EOS:
            break
    assert all(t == 0 for t in row[j:])
    return live, calls, j


@gpus(1)
@pytest.mark.skipif(not all(map(os.path.exists, (DATA, MODEL))), reason="needs the devbox chess files")
@pytest.mark.parametrize("fast", [False, True])  # fastrl --fast: the row layout read by the kernel
def test_decoder_keeps_a_sampled_pad(fast):
    """A chess model that samples the pad at about 5% of the positions (its pad logit set 3 below the log-sum-exp of the
    others, in the sampler's and the update's forward alike). Without keep_pad rows end at a sampled pad, which is not
    in the row. With it no row does: every row ends at EOS, its last call or a cap; a sampled pad comes back as
    pad + KEPT, counts towards the budget, is in sampled_mask and the log-probs of every sampled token (the kept pads
    and the tokens after them too) match the update's forward."""
    d = Dataset(DATA)
    c, _, w = load_model(MODEL)
    m, wh, n = Qwen2(c), half(w), 4
    head = m.logits
    m.logits = lambda w, hidden: (lambda z: torch.cat([(z[..., 1:].float().logsumexp(-1, keepdim=True) - 3).to(z.dtype), z[..., 1:]], -1))(head(w, hidden))
    prompts = d.prompts("rl", 6).cuda()
    sc = d.task.parse(prompts)["script"]

    def rows(keep):
        torch.manual_seed(1)
        tok, logp, _ = Decoder(m, 2624, 8.0, budget=BUDGET, max_ctx=CTX, rows=fast, kernel=fast, keep_pad=keep).generate(wh, prompts, n, sc)
        out = []
        for i, (row, lp) in enumerate(zip(tok.tolist(), logp)):
            g = i // n
            plen, H = int(sc["plen"][g]), int(sc["turns"][g])
            live, calls, j = walk(row, lp, [sc["env"][g, k, :sc["env_len"][g, k]].tolist() for k in range(H - 1)], H)
            out.append((live, calls == H or live[-1:] == [EOS] or len(live) == BUDGET or plen + j >= CTX))
        return tok, logp, out

    _, _, old = rows(False)
    assert not all(ended for _, ended in old) and not any(KEPT in live for live, _ in old)  # rows that end at a pad
    tok, logp, new = rows(True)
    assert all(ended for _, ended in new) and sum(KEPT in live for live, _ in new) > len(new) // 2
    mask = sampled_mask(tok, 0)
    assert (mask.sum(1) == torch.tensor([len(live) for live, _ in new], device="cuda")).all() and int(mask.sum(1).max()) <= BUDGET
    assert ((tok == KEPT) & mask).sum() == (tok == KEPT).sum() > 0 and (logp[tok == KEPT] < 0).all()
    R = int((tok != 0).sum(1).max())
    with torch.no_grad():
        ref = m.train_logprobs(wh, prompts, tok[:, :R] % ENV, n, sc["plen"])
    diff = (logp[:, :R] - ref).abs()
    assert diff[mask[:, :R]].mean() < 4e-3 and diff[mask[:, :R]].max() < 0.5 and (logp[~mask] == 0).all()
    assert diff[(tok == KEPT)[:, :R]].max() < 0.5
    judged = d.task.judge(tok, d.task.parse(prompts), torch.arange(len(prompts), device="cuda").repeat_interleave(n))
    kept = (tok == KEPT).any(1)
    assert (judged["strict"][kept] == 0).all() and (judged["strict"] <= judged["score"]).all()
