"""Model directories against HF transformers, and the decoder against the teacher-forced forward."""

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from conftest import gpus
from data import Dataset
from model import ARCH, Decoder, Qwen2, evaluate, half, hf_config, init_weights, load_model, response_mask, save_model
from tasks import EOS, PAD


@pytest.mark.parametrize("size", ["2XS", "S"])
def test_init_matches_hf_layout(size):
    c = hf_config(size, 37, 256)
    ref = Qwen2ForCausalLM(Qwen2Config(**c)).state_dict()
    w = init_weights(c, 0)
    assert {k: v.shape for k, v in w.items()} == {k: v.shape for k, v in ref.items() if k != "lm_head.weight"}
    assert w["model.embed_tokens.weight"][PAD].abs().sum() == 0
    std = torch.cat([v.flatten() for k, v in w.items() if v.ndim == 2]).std()
    assert abs(std - 0.02) < 1e-3
    assert torch.equal(init_weights(c, 0)["model.norm.weight"], w["model.norm.weight"])
    assert not torch.equal(init_weights(c, 1)["model.embed_tokens.weight"], w["model.embed_tokens.weight"])


@gpus(1)
def test_model_dir_loads_in_hf(sudoku_data, tmp_path):
    """save_model -> HF AutoModelForCausalLM / AutoTokenizer: same logits (fp32) and token ids."""
    d = Dataset(sudoku_data)
    c = hf_config("2XS", len(d.task.WORDS), d.width)
    w = {k: v.cuda() for k, v in init_weights(c, 3).items()}
    w = {k: v + 0.02 * torch.randn_like(v) for k, v in w.items()}  # break the unit norms / zero biases
    save_model(str(tmp_path / "m"), w, c, {"config": d.cfg})
    c2, synth, w2 = load_model(str(tmp_path / "m"))
    assert c2 == c and synth == {"config": d.cfg} and all(torch.equal(w[k], w2[k]) for k in w)
    hf = AutoModelForCausalLM.from_pretrained(str(tmp_path / "m"), torch_dtype=torch.float32).cuda().eval()
    ids = torch.from_numpy(d.split("val")[:8].astype("int64")).cuda()
    m = Qwen2(c)
    mine = m.logits(w, m.forward(w, ids, torch.arange(ids.shape[1], device="cuda"), m.causal()))
    with torch.no_grad():
        ref = hf(ids).logits
    assert (mine - ref).abs().max() < 1e-4
    tok = AutoTokenizer.from_pretrained(str(tmp_path / "m"))
    for row in ids[:, :d.prompt_len].tolist():
        assert tok(" ".join(d.task.WORDS[t] for t in row), add_special_tokens=False)["input_ids"] == row


@gpus(1)
@pytest.mark.parametrize("kw", [{}, {"rows": True}, {"kernel": True}, {"rows": True, "kernel": True}], ids=str)
@pytest.mark.parametrize("mem_gb", [4.0, 0.001])
def test_decoder_logprobs_match_forward(sudoku_data, mem_gb, kw):
    """Sampled tokens' log-probs and the EOS / pad layout against train_logprobs on the same tokens (fp16), whether the
    prompts are decoded in one chunk or one per chunk, in the grouped or the row layout, with or without the read kernel."""
    d = Dataset(sudoku_data)
    c = hf_config("2XS", len(d.task.WORDS), d.width)
    w = half({k: v.cuda() for k, v in init_weights(c, 0).items()})
    m = Qwen2(c)
    prompts = d.prompts("dev", 12).cuda()
    torch.manual_seed(0)
    check_samples(c, w, prompts, *Decoder(m, 70, mem_gb, **kw).generate(w, prompts, 4))


@gpus(1)
@pytest.mark.parametrize("n,M", [(1, 2), (5, 3)])
def test_read_kernel_matches_reference(n, M):
    """attn.read against its tensor-operation reference: rows of every length from 0 (kept as started) to the cache's
    width, queries given as a view (the decoder's)."""
    import attn
    torch.manual_seed(0)
    G, kvh, W, dim = 7, 4, 150, 128
    K, V = (0.5 * torch.randn(2, G, kvh, n, W, dim, device="cuda")).half()
    q = (torch.randn(G, n, kvh, M, dim, device="cuda") * dim ** -0.5).half().transpose(1, 2)
    o0, lse0 = torch.randn(G, kvh, n, M, dim, device="cuda").half(), 4 + torch.randn(G, kvh, n, M, device="cuda")
    lens = torch.randint(0, W + 1, (G * n,), device="cuda").int()
    lens[:2] = torch.tensor([0, W])
    (o, lse), (ro, rlse) = attn.read(q, K, V, lens, o0, lse0), attn.read_reference(q, K, V, lens, o0, lse0)
    assert (o.float() - ro.float()).abs().max() < 2e-3 and (lse - rlse).abs().max() < 1e-4
    assert torch.equal(o[0, :, 0], o0[0, :, 0]) and torch.equal(lse[0, :, 0], lse0[0, :, 0])
    (o, lse), (ro, rlse) = attn.read(q, K, V, lens), attn.read_reference(q, K, V, lens)  # no part before
    some = (lens > 0).view(G, 1, n, 1)
    assert (o.float() - ro.float()).abs().max() < 2e-3 and torch.where(some, lse - rlse, 0).abs().max() < 1e-4
    assert (o[0, :, 0] == 0).all() and (lse[0, :, 0] == float("-inf")).all() and (rlse[0, :, 0] == float("-inf")).all()


@gpus(1)
def test_decoder_grows_and_parks_caches(sudoku_data, monkeypatch):
    """Response caches grown a segment at a time under a budget that holds every prompt only at the first width: the
    layout splits, its last groups wait in host memory and resume, and the samples still match train_logprobs."""
    import model
    monkeypatch.setattr(model, "GROW", model.SEG)
    d = Dataset(sudoku_data)
    c = hf_config("2XS", len(d.task.WORDS), d.width)
    w = half({k: v.cuda() for k, v in init_weights(c, 0).items()})
    prompts = d.prompts("dev", 12).cuda()
    dec = Decoder(Qwen2(c), 70, 1.0)
    dec.mem = dec.kv_bytes * 12 * (prompts.shape[1] + 4 * model.SEG)
    splits, split = [], dec._split
    monkeypatch.setattr(dec, "_split", lambda st, p, g: splits.append(g) or split(st, p, g))
    torch.manual_seed(0)
    check_samples(c, w, prompts, *dec.generate(w, prompts, 4))
    assert splits


def check_samples(c, w, prompts, tok, logp, ent):
    mask = response_mask(tok)
    assert tok.shape == (4 * len(prompts), 70) and (tok[~mask] == PAD).all()
    assert ((tok == EOS).sum(1) <= 1).all() and ((tok == EOS).any(1) | mask.all(1)).all()
    with torch.no_grad():
        ref = Qwen2(c).train_logprobs(w, prompts, tok, 4)
    assert ((logp - ref).abs() * mask).max() < 2e-2
    assert ((ent > 0) | ~mask).all()


@gpus(1)
@pytest.mark.parametrize("rows", [12, 40, 10 ** 6])
def test_evaluate_maps_samples_to_prompts(sudoku_data, rows):
    """evaluate judges each chunk's samples against their own prompts: a decoder that returns the demonstration for even
    prompts and a lone DONE for odd ones scores exactly 0.5, however the prompts are chunked."""
    d = Dataset(sudoku_data)
    dev = torch.from_numpy(d.split("dev")[:30].astype("int64")).cuda()
    prompts, demos = dev[:, :d.prompt_len], dev[:, d.prompt_len:]
    wrong = torch.full_like(demos[0], PAD)
    wrong[:2] = torch.tensor([d.task.ids["DONE"], EOS])
    which = {tuple(p.tolist()): i for i, p in enumerate(prompts)}

    class DemoDecoder:
        def generate(self, w, chunk, n):
            ids = [which[tuple(p.tolist())] for p in chunk]
            return (torch.stack([demos[i] if i % 2 == 0 else wrong for i in ids]).repeat_interleave(n, 0),)

    out = evaluate(d.task, DemoDecoder(), None, prompts, d.task.parse(prompts), 4, rows)
    assert out["score"] == 0.5 and out["valid_format"] == 1.0


@gpus(1)
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float16, 5e-3)])
def test_ops_match_the_model_functions(dtype, tol):
    """ops.norm, ops.norm_rotate (with and without the norm) and ops.swiglu against model.rms, model.rotate and
    F.silu(g) * u: outputs and gradients (of the input and the weight), float32 to float rounding and float16 to its own;
    sizes that are not powers of 2 (the 100m's width, a 24-wide head)."""
    import torch.nn.functional as F

    import model
    import ops
    torch.manual_seed(0)
    N, T, eps = 3, 37, 1e-6
    rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()

    def same(f, g, inputs, gy):
        (y0, y1), grads = (f(), g()), [torch.autograd.grad(h(), inputs, gy) for h in (f, g)]
        assert rel(y1, y0) < tol and all(rel(b, a) < tol for a, b in zip(*grads))
    for D in (512, 768):
        x, w = torch.randn(N, T, D, device="cuda", dtype=dtype, requires_grad=True), (1 + 0.1 * torch.randn(D, device="cuda")).to(dtype).requires_grad_()
        same(lambda: model.rms(x, w, eps), lambda: ops.norm(x, w, eps), [x, w], torch.randn(N, T, D, device="cuda", dtype=dtype))
        u = torch.randn(N, T, D, device="cuda", dtype=dtype, requires_grad=True)
        same(lambda: F.silu(x) * u, lambda: ops.swiglu(x, u), [x, u], torch.randn(N, T, D, device="cuda", dtype=dtype))
    for H, d in ((4, 128), (12, 128), (4, 24)):
        pos = torch.arange(5, 5 + T, device="cuda").float()[:, None] / (1e6 ** (torch.arange(0, d, 2, device="cuda").float() / d))
        cos, sin = torch.cat([pos, pos], -1).cos().to(dtype), torch.cat([pos, pos], -1).sin().to(dtype)
        x, w = torch.randn(N, T, H, d, device="cuda", dtype=dtype, requires_grad=True), (1 + 0.1 * torch.randn(d, device="cuda")).to(dtype).requires_grad_()
        gy = torch.randn(N, T, H, d, device="cuda", dtype=dtype)
        heads = lambda z: z.transpose(1, 2)  # the model's layout: (N, heads, T, d)
        same(lambda: heads(model.rotate(model.rms(heads(x), w, eps), cos, sin)), lambda: ops.norm_rotate(x, w, eps, cos, sin), [x, w], gy)
        same(lambda: heads(model.rotate(heads(x), cos, sin)), lambda: ops.norm_rotate(x, None, 0.0, cos, sin), [x], gy)


@gpus(1)
@pytest.mark.parametrize("size", ["2XS", "100m"])
def test_fast_forward_matches(size):
    """Qwen2.train_logprobs with fast (ops' kernels) against the plain forward, in float32: log-probs and the gradient
    of every weight (Qwen2: no head norms; Qwen3: a width and heads that are not powers of 2)."""
    torch.manual_seed(0)
    c = hf_config(size, 40, 256)
    weights = {k: (v + 0.05 * torch.randn_like(v)).cuda() for k, v in init_weights(c, 0).items()}
    prompts, resp = torch.randint(3, 40, (3, 12)).cuda(), torch.randint(3, 40, (12, 30)).cuda()
    gy, out = torch.randn(12, 30, device="cuda"), []
    for fast in (False, True):
        m, w = Qwen2(c), {k: v.clone().requires_grad_() for k, v in weights.items()}
        m.fast = fast
        logp = m.train_logprobs(w, prompts, resp, 4)
        (logp * gy).sum().backward()
        out.append((logp.detach(), torch.cat([p.grad.flatten() for p in w.values()])))
    assert (out[0][0] - out[1][0]).abs().max() < 1e-4 and (out[0][1] - out[1][1]).norm() < 1e-5 * out[0][1].norm()
