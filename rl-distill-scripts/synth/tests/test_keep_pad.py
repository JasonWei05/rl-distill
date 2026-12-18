"""fastrl --pad (model.Decoder keep_pad, pad_ends) on chess rows: a sampled pad (the chess <bos>, id 0) is a kept, trained
token that ends the row (end, the default) or lets it go on (keep), instead of ending the row outside the loss (drop).
The decoder test needs a built chess dataset with an rl split and a chess checkpoint (CHESS_DATA, CHESS_MODEL: the devbox
copies; skipped without them) and one GPU; the others run anywhere."""

import os
import types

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


def test_pad_is_a_flag_a_resumed_run_repeats():
    """--pad: without it a sampled pad ends its row as a trained token where rollouts follow a script (the base's
    env_token_id: chess) and is dropped elsewhere; --keep-pad is --pad keep. A checkpoint saves the mode; one from
    before --pad ran "keep" if it saved keep_pad (the reruns), else "drop"."""
    parse = lambda *more: fastrl.parser().parse_args(["--base", "b", "--data", "d", "--out", "o", "--batch", "64", "--seed", "0",
                                                      "--steps", "1", *more, "--wandb-project", "p", "--wandb-id", "i"])
    chess, other = {"env_token_id": 84, "pad_token_id": 0}, {"pad_token_id": 0}
    assert parse().pad is None and not parse().keep_pad and parse("--keep-pad").keep_pad
    assert fastrl.pad_mode(parse(), chess) == "end" and fastrl.pad_mode(parse(), other) == "drop"
    assert [fastrl.pad_mode(parse("--pad", m), chess) for m in fastrl.PAD_MODES] == ["end", "keep", "drop"]
    assert fastrl.pad_mode(parse("--keep-pad"), chess) == fastrl.pad_mode(parse("--keep-pad", "--pad", "keep"), other) == "keep"
    with pytest.raises(AssertionError):
        fastrl.pad_mode(parse("--keep-pad", "--pad", "end"), chess)
    drop, keep, end = (flags(pad=m) for m in ("drop", "keep", "end"))
    before = saved(drop, 8e-5, 8, ("minibatches", "lr", "n"))  # a checkpoint from before the flags
    rerun = {**before, "keep_pad": True}                        # one of a --keep-pad run of 2026-12-16 / 17
    now = {**before, "keep_pad": False, "pad": "end"}           # one of a run with the default
    mismatch = lambda s, a: fastrl.resume_mismatch(s, a, 8e-5, 8, RL)
    assert [mismatch(before, a) for a in (drop, keep, end)] == [[], ["pad"], ["pad"]]
    assert [mismatch(rerun, a) for a in (drop, keep, end)] == [["pad"], [], ["pad"]]
    assert [mismatch(now, a) for a in (drop, keep, end)] == [["pad"], ["pad"], []]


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


def test_a_sampled_pad_by_mode():
    """One scripted decode step on the CPU around a stand-in model, three rows that sample the pad, a move token and
    <eos>. drop: the pad ends its row and is not a sampled token (no log-prob, not counted). keep: it is one (pad +
    KEPT, its log-prob, counted towards the budget) and the row goes on. end (keep_pad with pad_ends, fastrl's default):
    it is one and ends the row, as the <eos> does in every mode."""
    V, B, PAD_ID, MOVE = len(Chess.WORDS), 3, 0, 9
    logits = torch.zeros(B, V)
    logits[0, PAD_ID], logits[1, MOVE], logits[2, EOS] = 12.0, 12.0, 12.0
    ref = logits.log_softmax(-1)[0, PAD_ID].item()
    assert -1e-2 < ref < 0
    for mode in fastrl.PAD_MODES:
        dec = Decoder.__new__(Decoder)
        dec.eos, dec.pad, dec.call, dec.budget, dec.max_ctx = EOS, PAD_ID, CALL, 100, 1000
        dec.keep_pad, dec.pad_ends = mode != "drop", mode == "end"
        dec.m = types.SimpleNamespace(forward=lambda w, tok, pos, attend: torch.zeros(len(tok), 1, 4),
                                      logits=lambda w, hidden: torch.zeros(len(hidden), V))
        dec._attend = lambda st, W: None
        zero = lambda: torch.zeros(1, B, dtype=torch.long)
        st = {"t": torch.zeros(1, dtype=torch.long), "rows": torch.arange(B).view(1, B), "done": torch.zeros(1, B, dtype=torch.bool),
              "pos": zero() + 10, "env": torch.zeros(1, B, 5, 8, dtype=torch.long), "env_len": torch.zeros(1, B, 5, dtype=torch.long),
              "turns": zero() + 2, "calls": zero(), "fpos": zero(), "fleft": zero(), "count": zero(), "logits": logits.clone()}
        out = {"tok": torch.zeros(B, 4, dtype=torch.long), "logp": torch.zeros(B, 4), "ent": torch.zeros(B, 4)}
        torch.manual_seed(0)
        dec._script_step(None, st, out, None, None)
        tok, lp, done, count = out["tok"][:, 0].tolist(), out["logp"][:, 0].tolist(), st["done"][0].tolist(), st["count"][0].tolist()
        assert tok[1:] == [MOVE, EOS] and done[1:] == [False, True] and count[1:] == [1, 1] and lp[1] < 0 and lp[2] < 0, mode
        want = {"drop": (PAD_ID, 0.0, True, 0), "keep": (KEPT, ref, False, 1), "end": (KEPT, ref, True, 1)}[mode]
        assert (tok[0], lp[0], done[0], count[0]) == pytest.approx(want), mode
        assert sampled_mask(out["tok"], PAD_ID)[:, 0].tolist() == [mode != "drop", True, True]


def walk(row, lp, replies, H, ends=False):
    """A decoded row's sampled tokens, its calls and the index after its last token; the replies after its calls are the
    script's (+ ENV, log-prob 0) and nothing follows its end (with ends, a kept pad is an end)."""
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
        elif t == EOS or (ends and t == KEPT):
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
    and the tokens after them too) match the update's forward. With pad_ends too (fastrl's default, --pad end) a row
    ends at its first sampled pad, which is its last token: kept, in sampled_mask, its log-prob the update's."""
    d = Dataset(DATA)
    c, _, w = load_model(MODEL)
    m, wh, n = Qwen2(c), half(w), 4
    head = m.logits
    m.logits = lambda w, hidden: (lambda z: torch.cat([(z[..., 1:].float().logsumexp(-1, keepdim=True) - 3).to(z.dtype), z[..., 1:]], -1))(head(w, hidden))
    prompts = d.prompts("rl", 6).cuda()
    sc = d.task.parse(prompts)["script"]

    def rows(keep, ends=False):
        torch.manual_seed(1)
        dec = Decoder(m, 2624, 8.0, budget=BUDGET, max_ctx=CTX, rows=fast, kernel=fast, keep_pad=keep, pad_ends=ends)
        tok, logp, _ = dec.generate(wh, prompts, n, sc)
        out = []
        for i, (row, lp) in enumerate(zip(tok.tolist(), logp)):
            g = i // n
            plen, H = int(sc["plen"][g]), int(sc["turns"][g])
            live, calls, j = walk(row, lp, [sc["env"][g, k, :sc["env_len"][g, k]].tolist() for k in range(H - 1)], H, ends)
            out.append((live, calls == H or live[-1:] == [EOS] or len(live) == BUDGET or plen + j >= CTX))
        return tok, logp, out

    def matches(tok, logp, lens):
        """The sampled tokens are sampled_mask's, kept pads among them, and their log-probs the update's forward's."""
        mask = sampled_mask(tok, 0)
        assert (mask.sum(1) == torch.tensor(lens, device="cuda")).all() and int(mask.sum(1).max()) <= BUDGET
        assert ((tok == KEPT) & mask).sum() == (tok == KEPT).sum() > 0 and (logp[tok == KEPT] < 0).all()
        R = int((tok != 0).sum(1).max())
        with torch.no_grad():
            ref = m.train_logprobs(wh, prompts, tok[:, :R] % ENV, n, sc["plen"])
        diff = (logp[:, :R] - ref).abs()
        assert diff[mask[:, :R]].mean() < 4e-3 and diff[mask[:, :R]].max() < 0.5 and (logp[~mask] == 0).all()
        assert diff[(tok == KEPT)[:, :R]].max() < 0.5

    _, _, old = rows(False)
    assert not all(ended for _, ended in old) and not any(KEPT in live for live, _ in old)  # rows that end at a pad
    tok, logp, new = rows(True)
    assert all(ended for _, ended in new) and sum(KEPT in live for live, _ in new) > len(new) // 2
    matches(tok, logp, [len(live) for live, _ in new])
    judge = lambda tok: d.task.judge(tok, d.task.parse(prompts), torch.arange(len(prompts), device="cuda").repeat_interleave(n))
    assert (judge(tok)["score"][(tok == KEPT).any(1)] == 0).all()
    tok, logp, end = rows(True, ends=True)
    at_pad = [live[-1:] == [KEPT] for live, _ in end]
    assert all(live.count(KEPT) == at for (live, _), at in zip(end, at_pad)) and sum(at_pad) > len(end) // 2  # its last token
    assert all(ended or at for (_, ended), at in zip(end, at_pad)) and not all(ended for _, ended in end)
    matches(tok, logp, [len(live) for live, _ in end])
    assert (judge(tok)["score"][(tok == KEPT).any(1)] == 0).all()
    assert [live[:len(a)] for (live, _), (a, _) in zip(end, old)] == [a for a, _ in old]  # the same samples up to the pad
