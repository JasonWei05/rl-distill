"""The decoder's layouts on the CPU (the steps run eagerly: no CUDA graphs; attn.read by its reference): the row layout,
its admission width and the read kernel's path against the grouped layout, and sampled log-probs against the forward."""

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

    def run(self, w, st, out, t, stop, W, Lp, step):
        while t < stop:
            step(w, st, out, W, Lp)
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


def test_grouped_sampled_logprobs_match_forward(cpu):
    """Sampled rows in the grouped layout: the EOS / pad layout, and each sampled token's log-prob against the
    teacher-forced train_logprobs on the same tokens."""
    c, w = cpu
    G, Lp, n = 10, 12, 4
    prompts = torch.randint(3, V, (G, Lp))
    tok, logp, ent = Decoder(Qwen2(c), R, 1.0, 40, 75).generate(w, prompts, n)
    mask = response_mask(tok)
    assert tok.shape == (G * n, R) and (tok[~mask] == PAD).all() and (~mask).any()
    ref = Qwen2(c).train_logprobs(w, prompts, tok, n)
    assert ((logp - ref).abs() * mask).max() < 2e-2 and ((ent > 0) | ~mask).all()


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
