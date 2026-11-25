"""The decoder's row layout and its admission width against the grouped layout, on the CPU (as test_refill.py):

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. python -m pytest -q --noconftest tests/test_rows.py
"""

import pytest
import torch

import model
from model import Decoder, Qwen2, response_mask
from tasks import ENV, PAD
from test_refill import R, V, cpu, greedy, script, varied  # noqa: F401 (fixtures)


def setup(c, scripted, G=10, Lp=12, n=4):
    """Prompts (scripted: with a script) and the config whose EOS (and call token) the greedy rows emit at many steps."""
    prompts, sc = script(G, Lp) if scripted else (torch.randint(3, V, (G, Lp)), None)
    first = Decoder(Qwen2(c), R, 1.0, 40, 75).generate(Decoder.w, prompts, n, sc)[0]
    c = {**c, "eos_token_id": varied(first % ENV)}
    if scripted:
        c["env_token_id"] = varied(first % ENV, (c["eos_token_id"],))
    return c, prompts, sc


def same(out, ref):
    assert out[0].shape == ref[0].shape and torch.equal(out[0], ref[0])
    live = ref[0] != PAD  # after EOS the unscripted rows' log-probs are of pads under the layout's leftovers (masked)
    assert ((out[1] - ref[1]).abs() * live).max() < 2e-2 and ((out[2] - ref[2]).abs() * live).max() < 2e-2


@pytest.mark.parametrize("kernel", [False, True])
@pytest.mark.parametrize("scripted", [False, True])
@pytest.mark.parametrize("keep", [0.9, 0.5])
def test_rows_match_grouped_greedy(cpu, greedy, monkeypatch, scripted, keep, kernel):
    """Greedy decoding: the row layout gives the grouped layout's tokens, log-probs and entropies (row g n + j), through
    several compactions that drop finished prompts."""
    c, Decoder.w = cpu
    n = 4
    c, prompts, sc = setup(c, scripted)
    monkeypatch.setattr(model, "ROWS_KEEP_FRAC", keep)
    monkeypatch.setattr(model, "READ_KEEP_FRAC", keep)
    new = Decoder(Qwen2(c), R, 1.0, 40, 75, rows=True, kernel=kernel)
    shapes, compact = [], new._compact
    monkeypatch.setattr(new, "_compact", lambda st, f=False: compact(st, f) or shapes.append((st["G"], st["c"], len(st["Kp"][0]))))
    ref, out = Decoder(Qwen2(c), R, 1.0, 40, 75).generate(Decoder.w, prompts, n, sc), new.generate(Decoder.w, prompts, n, sc)
    lens = (ref[0] != PAD).sum(1)
    assert (lens < R).any() and len(set(lens.tolist())) > 2
    assert keep < 0.9 or (len(set(shapes)) > 2 and min(s[2] for s in shapes) < len(prompts))  # greedy: a prompt's rows end together
    same(out, ref)


@pytest.mark.parametrize("kernel", [False, True])
@pytest.mark.parametrize("scripted", [False, True])
def test_rows_park_and_resume(cpu, greedy, monkeypatch, scripted, kernel):
    """A budget that holds every prompt only at the first width: the row layout moves its last prompts to host memory
    (cut at a prompt, the grid renumbered) and resumes them; same tokens."""
    c, Decoder.w = cpu
    n = 4
    c, prompts, sc = setup(c, scripted)
    ref = Decoder(Qwen2(c), R, 1.0, 40, 75).generate(Decoder.w, prompts, n, sc)
    new = Decoder(Qwen2(c), R, 1.0, 40, 75, rows=True, kernel=kernel, admit=model.GROW)
    new.mem = new.kv_bytes * len(prompts) * (prompts.shape[1] + n * model.GROW)
    splits, split = [], new._split
    monkeypatch.setattr(new, "_split", lambda st, p, g: splits.append((p, g)) or split(st, p, g))
    same(new.generate(Decoder.w, prompts, n, sc), ref)
    assert len(splits) > 1


@pytest.mark.parametrize("rows,kernel", [(False, False), (True, False), (False, True), (True, True)])
def test_admit_width_chunks(cpu, greedy, monkeypatch, rows, kernel):
    """admit: the prompts decode in chunks that fit at that response width (here at most 3 prompts at a time, the rest
    in chunks of like size; none moved to host memory); same tokens as in one chunk."""
    c, Decoder.w = cpu
    n = 4
    c, prompts, sc = setup(c, True)
    ref = Decoder(Qwen2(c), R, 1.0, 40, 75).generate(Decoder.w, prompts, n, sc)
    new = Decoder(Qwen2(c), R, 1.0, 40, 75, rows=rows, admit=new_slots(c), kernel=kernel)
    new.mem = new.kv_bytes * 3 * (prompts.shape[1] + n * new.slots)
    chunks, gen = [], new._generate
    monkeypatch.setattr(new, "_generate", lambda w, p, n, s: chunks.append(len(p)) or gen(w, p, n, s))
    monkeypatch.setattr(new, "_split", lambda *a: pytest.fail("moved to host memory"))
    same(new.generate(Decoder.w, prompts, n, sc), ref)
    assert chunks == [3, 3, 2, 2]


def new_slots(c):
    return Decoder(Qwen2(c), R, 1.0, 40, 75).slots


@pytest.mark.parametrize("kernel", [False, True])
@pytest.mark.parametrize("scripted", [False, True])
def test_rows_sampled_logprobs_match_forward(cpu, monkeypatch, scripted, kernel):
    """Sampled rows in the row layout (rows of a prompt end at different steps: they leave one by one and the prompts'
    grid shrinks): the EOS / pad layout, and each sampled token's log-prob against train_logprobs on the same tokens."""
    c, w = cpu
    G, Lp, n = 10, 12, 4
    prompts, sc = script(G, Lp) if scripted else (torch.randint(3, V, (G, Lp)), None)
    if scripted:
        c = {**c, "env_token_id": 7}
    dec = Decoder(Qwen2(c), R, 1.0, 40, 75, rows=True, kernel=kernel)
    shapes, compact = [], dec._compact
    monkeypatch.setattr(dec, "_compact", lambda st, f=False: compact(st, f) or shapes.append((st["G"], st["c"], len(st["Kp"][0]))))
    torch.manual_seed(1)
    tok, logp, ent = dec.generate(w, prompts, n, sc)
    assert any(g % n for g, _, _ in shapes) and min(p for _, _, p in shapes) < G
    assert kernel or min(c_ for _, c_, _ in shapes) < n  # the kernel's grid: a power of 2, and fewer compactions
    if scripted:
        mask = (tok != PAD) & (tok < ENV)
        assert (tok >= ENV).any()
        ref = Qwen2(c).train_logprobs(w, prompts, tok % ENV, n, sc["plen"])
    else:
        mask = response_mask(tok)
        assert (tok[~mask] == PAD).all() and (~mask).any()
        ref = Qwen2(c).train_logprobs(w, prompts, tok, n)
    assert tok.shape == (G * n, R) and ((logp - ref).abs() * mask).max() < 2e-2 and ((ent > 0) | ~mask).all()


@pytest.mark.parametrize("padded", [False, True])
def test_train_logprobs_of_any_rows(cpu, padded):
    """train_logprobs on rows picked in any order, each with its prompt's index (right-padded prompts: and its length),
    against the grouped call (n rows per prompt) on the same rows, in fp32."""
    c, w = cpu
    w = {k: v.float() for k, v in w.items()}
    G, Lp, n, r = 6, 12, 4, 20
    prompts, sc = script(G, Lp)
    plen = sc["plen"] if padded else None
    if not padded:
        prompts = torch.randint(3, V, (G, Lp))
    resp, lens = torch.randint(3, V, (G * n, r)), torch.randint(2, r + 1, (G * n,))
    ref = Qwen2(c).train_logprobs(w, prompts, resp, n, plen)
    pick = torch.randperm(G * n)[:15]
    pick = pick[lens[pick].argsort(descending=True)]
    g, each = (pick // n).unique(return_inverse=True)
    top = int(lens[pick].max())
    out = Qwen2(c).train_logprobs(w, prompts[g], resp[pick, :top], each, *((plen[g], lens[pick]) if padded else ()))
    valid = torch.arange(top) < lens[pick, None]
    assert out.shape == (15, top) and ((out - ref[pick, :top]).abs() * valid).max() < 1e-4


def test_rows_admit_what_the_last_chunk_held(cpu, monkeypatch):
    """The row layout's default admission: the decoder's first chunk at the full width, the later ones at the slots per
    row the chunk before held at most (_peak, from its rows' lengths; the test's few rows predict the next chunk's poorly, so
    some move to host memory); sampled tokens' log-probs against train_logprobs."""
    c, w = cpu
    G, Lp, n = 24, 12, 4
    prompts = torch.randint(3, V, (G, Lp))
    dec = Decoder(Qwen2(c), R, 1.0, 40, 75, rows=True)
    dec.mem = dec.kv_bytes * 3 * (Lp + n * dec.slots)
    chunks, gen = [], dec._generate
    monkeypatch.setattr(dec, "_generate", lambda w, p, n, s: chunks.append(len(p)) or gen(w, p, n, s))
    torch.manual_seed(2)
    tok, logp, _ = dec.generate(w, prompts, n)
    assert chunks[0] == 3 and sum(chunks) == G and min(chunks[1:]) > 3  # more prompts at a time than at the full width
    lens = (tok[:12] != PAD).sum(1)  # the first chunk's rows: held = the rows longer than k GROW slots x (k + 1) GROW slots
    held = max(int((lens > k * model.GROW).sum()) * (k + 1) * model.GROW for k in range(5))
    assert dec._peak(tok[:12]) == int(model.ADMIT_MARGIN * held / 12) + 1
    mask = response_mask(tok)
    assert ((logp - Qwen2(c).train_logprobs(w, prompts, tok, n)).abs() * mask).max() < 2e-2
    assert dec.held == dec._peak(tok[-n * chunks[-1]:])  # kept for the next generate(): its first chunk is not at the full width
    chunks.clear()
    dec.generate(w, prompts, n)
    assert chunks[0] > 3
