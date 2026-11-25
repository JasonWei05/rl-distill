"""The decoder's continuous refill against the chunked layout, on the CPU (the steps run eagerly: no CUDA graphs). The
suite's conftest starts an NCCL group, which needs a GPU; on a CPU-only machine run

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. python -m pytest -q --noconftest tests/test_refill.py
"""

import itertools

import pytest
import torch

import model
from model import Decoder, Qwen2, half, hf_config, init_weights, response_mask
from tasks import ENV, PAD

V, R = 40, 70


@pytest.fixture
def cpu(monkeypatch):
    """The decoder on the CPU: no CUDA streams or graphs (each segment's steps run eagerly), 8-token segments."""
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: None)
    flash = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu
    monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_flash_attention", lambda q, k, v, scale: flash(q, k, v, scale=scale))
    monkeypatch.setattr(model.attn, "read", model.attn.read_reference)
    monkeypatch.setattr(model, "SEG", 8)
    monkeypatch.setattr(model, "GROW", 16)

    def run(self, w, st, out, t, stop, buckets, Lp, step):
        while t < stop:
            step(w, st, out, buckets, Lp)
            t += 1
            if t % 8 == 0 and bool(st["done"].all()):
                break
        return t
    monkeypatch.setattr(Decoder, "_run", run)
    torch.manual_seed(0)
    c = hf_config("2XS", V, 256)
    w = half({k: v + 0.05 * torch.randn_like(v) for k, v in init_weights(c, 0).items()})
    return c, w


@pytest.fixture
def greedy(monkeypatch):
    """Sampling replaced by the argmax (the noise set to 1): the same tokens whatever the layout."""
    sample = model.sample
    monkeypatch.setattr(model, "sample", lambda logits, noise, done, pad: sample(logits, torch.ones_like(noise), done, pad))


def decoders(c, Lp, n, rows, groups):
    """The chunked decoder (every prompt in one layout) and a refill one whose layout holds `groups` groups of `rows`."""
    old, new = Decoder(Qwen2(c), R, 1.0, 40, 75), Decoder(Qwen2(c), R, 1.0, 40, 75, refill=True, refill_rows=rows)
    new.mem = new.kv_bytes * groups * (Lp + rows * new.slots)
    return old, new


def varied(tok, skip=()):
    """The token (not pad, EOS or skip) whose first step in the rows takes the most values (rows end at many steps)."""
    first = lambda x: torch.where((tok == x).any(1), (tok == x).int().argmax(1), tok.shape[1])
    return max((x for x in range(2, V) if x not in skip), key=lambda x: len(set(first(x).tolist())))


def script(G, Lp):
    plen = torch.randint(6, Lp + 1, (G,))
    prompts = torch.randint(3, V, (G, Lp)).masked_fill(torch.arange(Lp) >= plen[:, None], PAD)
    env_len = torch.randint(1, 5, (G, 3))
    env = torch.randint(3, V, (G, 3, 4)).masked_fill(torch.arange(4) >= env_len[..., None], PAD)
    return prompts, {"plen": plen, "env": env, "env_len": env_len, "turns": torch.randint(1, 4, (G,))}


@pytest.mark.parametrize("scripted", [False, True])
def test_refill_matches_chunked_greedy(cpu, greedy, monkeypatch, scripted):
    """Greedy decoding: the refill layout (5 groups of 2 rows at a time: many admissions; scripted, groups of several
    ages read in several buckets) gives the chunked layout's tokens, and the response tokens' log-probs and entropies, in
    row order g n + j. The EOS (and the call token) is a token the greedy rows emit, so rows end at different steps."""
    c, w = cpu
    G, Lp, n = 10, 12, 4
    prompts, sc = script(G, Lp) if scripted else (torch.randint(3, V, (G, Lp)), None)
    first = Decoder(Qwen2(c), R, 1.0, 40, 75).generate(w, prompts, n, sc)[0]
    c = {**c, "eos_token_id": varied(first % ENV)}
    if scripted:
        c["env_token_id"] = varied(first % ENV, (c["eos_token_id"],))
    old, new = decoders(c, Lp, n, 2, 5)
    admits, buckets, admit, bucket = [], [], new._admit, Decoder._buckets
    monkeypatch.setattr(new, "_admit", lambda *a: admits.append(len(a[2])) or admit(*a))
    monkeypatch.setattr(Decoder, "_buckets", staticmethod(lambda widths: buckets.append(bucket(widths)) or buckets[-1]))
    ref, out = old.generate(w, prompts, n, sc), new.generate(w, prompts, n, sc)
    lens = (ref[0] != PAD).sum(1)
    assert len(admits) > 3 and sum(admits) == G and (lens < R).any()
    if scripted:  # the greedy rows of a random model end at few distinct steps unscripted
        assert (ref[0] >= ENV).any() and len(set(lens.tolist())) > 3 and max(len(b) for b in buckets) > 1
    assert out[0].shape == (G * n, R) and torch.equal(out[0], ref[0])
    live = ref[0] != PAD  # after EOS the unscripted rows' log-probs are of pads under the layout's leftovers (masked)
    assert ((out[1] - ref[1]).abs() * live).max() < 2e-2 and ((out[2] - ref[2]).abs() * live).max() < 2e-2


@pytest.mark.parametrize("refill", [False, True])
def test_sampled_logprobs_match_forward(cpu, refill):
    """Sampled rows (either layout): the EOS / pad layout, and each sampled token's log-prob against the teacher-forced
    train_logprobs on the same tokens."""
    c, w = cpu
    G, Lp, n = 10, 12, 4
    prompts = torch.randint(3, V, (G, Lp))
    old, new = decoders(c, Lp, n, 2, 3)
    tok, logp, ent = (new if refill else old).generate(w, prompts, n)
    mask = response_mask(tok)
    assert tok.shape == (G * n, R) and (tok[~mask] == PAD).all() and (~mask).any()
    ref = Qwen2(c).train_logprobs(w, prompts, tok, n)
    assert ((logp - ref).abs() * mask).max() < 2e-2 and ((ent > 0) | ~mask).all()


def test_buckets_fewest_slots():
    """_buckets against every split of the groups into at most READ_BUCKETS runs."""
    torch.manual_seed(0)
    for _ in range(30):
        widths = sorted(torch.randint(1, 8, (int(torch.randint(1, 12, ())),)).mul(8).tolist(), reverse=True)
        got = Decoder._buckets(widths)
        assert [g0 for g0, _, _ in got] == [0] + [g1 for _, g1, _ in got[:-1]] and got[-1][1] == len(widths)
        assert len(got) <= model.READ_BUCKETS and all(W == widths[g0] for g0, _, W in got)
        best = min(sum((b - a) * widths[a] for a, b in zip((0, *cut), (*cut, len(widths))))
                   for k in range(model.READ_BUCKETS) for cut in itertools.combinations(range(1, len(widths)), k))
        assert sum((g1 - g0) * W for g0, g1, W in got) == best
