"""The policy: an HF Qwen2ForCausalLM or Qwen3ForCausalLM (tied embeddings) run functionally on a dict of weights in HF
names, and a sampler.

A model directory is an HF checkpoint (config.json, model.safetensors in fp32, tokenizer files) plus synth.json, the
experiment config it was trained on, so every consumer gets the task from the model (released checkpoints imported as
they are have no synth.json).
"""

import functools
import math
import os
import shutil

import torch
import torch.fx.experimental._config
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from torch.nn.attention.bias import causal_lower_right

import attn
import ops
from files import read_json, write_json
from tasks import BOS, ENV, EOS, PAD, SPECIAL, make_task

# The small elementwise / reduction steps (norms, rotary, attention merge, sampling) are compiled into one kernel each: the
# decode step is launch-bound. Shapes are dynamic, a size-1 dimension reuses the dynamic kernels and equal sizes get
# separate symbols, so nothing recompiles mid-decode (a compile inside graph capture fails).
fused = torch.compile(dynamic=True)
torch.fx.experimental._config.backed_size_oblivious = True
torch.fx.experimental._config.use_duck_shape = False

ARCH = {  # hidden layers heads kv_heads ffn [head size]
    "3XS": (96, 4, 4, 2, 384),     # 0.55M    Qwen2 (head size hidden / heads): the synthetic tasks
    "2XS": (128, 4, 4, 2, 512),    # 1.0M
    "XS": (192, 4, 4, 2, 768),     # 2.2M
    "S": (256, 4, 4, 2, 1024),     # 3.9M
    "L": (384, 6, 6, 3, 1536),     # 13.3M
    "20m": (512, 6, 4, 4, 1536, 128),      # 20.5M   Qwen3 with 128-wide heads: the pre2post-chess sizes (their released
    "32m": (512, 8, 8, 4, 1536, 128),      # 31.5M
    "50m": (512, 12, 8, 4, 1536, 128),     # 47.2M   configs; parameters over their 81 words)
    "100m": (768, 12, 12, 4, 2304, 128),   # 101.5M
    "200m": (768, 24, 12, 4, 2304, 128),   # 203.0M
    "410m": (1024, 28, 16, 4, 3072, 128),  # 411.2M
}
SEG = 32  # decode tokens per CUDA-graph segment
GROW = 8 * SEG  # response cache slots added at a time as the decode layout's responses grow
SCRIPT = ("pos", "env", "env_len", "turns", "calls", "fpos", "fleft", "count")  # scripted rows' decode state
COMPACT_KEEP_FRAC = 0.75  # compact the decode layout when the unfinished rows fit in this fraction of it
ROWS_KEEP_FRAC = 0.9  # the row layout: when the unfinished rows are at most this fraction of it (a compaction copies the
#                       caches once, about two decode steps' reads; a finished row is read every step until then)
ADMIT_MARGIN = 1.05  # the row layout: a chunk's prompts fit at this many times the last chunk's most slots per row
READ_KEEP_FRAC = 0.5  # the row layout with the read kernel (a finished row is not read; a compaction also captures a graph)
REFILL_FRAC = 0.125  # refill: drop finished groups (and admit new ones) once they are this fraction of the layout
READ_BUCKETS = 4  # refill: runs of groups of similar age whose attention reads its own number of response slots


def hf_config(arch, vocab_size, max_len, bos=BOS, eos=EOS, pad=PAD):
    """The HF config of ARCH[arch]: Qwen2ForCausalLM, or Qwen3ForCausalLM for a size with its own head size."""
    hidden, layers, heads, kv_heads, ffn, *head = ARCH[arch]
    c = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "vocab_size": vocab_size, "hidden_size": hidden,
         "intermediate_size": ffn, "num_hidden_layers": layers, "num_attention_heads": heads,
         "num_key_value_heads": kv_heads, "max_position_embeddings": max_len, "hidden_act": "silu", "rms_norm_eps": 1e-6,
         "rope_theta": 1e6, "rope_scaling": None, "tie_word_embeddings": True, "use_sliding_window": False,
         "sliding_window": None, "attention_dropout": 0.0, "initializer_range": 0.02, "bos_token_id": bos,
         "eos_token_id": eos, "pad_token_id": pad, "torch_dtype": "float32", "use_cache": True}
    if head:
        c.update(architectures=["Qwen3ForCausalLM"], model_type="qwen3", head_dim=head[0], attention_bias=False,
                 max_window_layers=layers)
    return c


def init_weights(c, seed):
    """HF Qwen2 / Qwen3 initialization (fp32): N(0, 0.02) matrices and embedding (the <pad> row, if there is one, zero),
    unit norms; Qwen2 has zero q / k / v biases, Qwen3 a norm over each head of q and k instead."""
    g = torch.Generator().manual_seed(seed)
    H, h, kvh, F_ = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["intermediate_size"]
    qwen3 = c["model_type"] == "qwen3"
    d = c["head_dim"] if qwen3 else H // h
    normal = lambda *shape: torch.randn(*shape, generator=g) * c["initializer_range"]
    w = {"model.embed_tokens.weight": normal(c["vocab_size"], H)}
    if c["pad_token_id"] is not None:
        w["model.embed_tokens.weight"][c["pad_token_id"]] = 0
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}."
        proj = lambda name, heads: {p + f"self_attn.{name}_proj.weight": normal(heads * d, H),
                                    **({} if qwen3 else {p + f"self_attn.{name}_proj.bias": torch.zeros(heads * d)})}
        w.update({p + "input_layernorm.weight": torch.ones(H), p + "post_attention_layernorm.weight": torch.ones(H),
                  **proj("q", h), **proj("k", kvh), **proj("v", kvh), p + "self_attn.o_proj.weight": normal(H, h * d),
                  p + "mlp.gate_proj.weight": normal(F_, H), p + "mlp.up_proj.weight": normal(F_, H),
                  p + "mlp.down_proj.weight": normal(H, F_)})
        if qwen3:
            w.update({p + "self_attn.q_norm.weight": torch.ones(d), p + "self_attn.k_norm.weight": torch.ones(d)})
    w["model.norm.weight"] = torch.ones(H)
    return w


def save_model(path, weights, hf_cfg, synth):
    """An HF model directory (written to path.tmp, then moved into place)."""
    tmp = path + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in weights.items()}, os.path.join(tmp, "model.safetensors"))
    task = make_task(synth["config"]["task"]) if "task" in synth["config"] else None  # None: a pretraining corpus's model
    files = [("config.json", hf_cfg), ("synth.json", synth)]
    if hasattr(task, "HF_FILES"):  # the task's own tokenizer files (a released checkpoint's)
        shutil.copytree(task.HF_FILES, tmp, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    elif task:
        tok = Tokenizer(models.WordLevel(vocab={w: i for i, w in enumerate(task.WORDS)}, unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.add_special_tokens([AddedToken(t, special=True) for t in SPECIAL])
        tok.save(os.path.join(tmp, "tokenizer.json"))
        special = {"bos_token": "<bos>", "eos_token": "<eos>", "unk_token": "<unk>", "pad_token": "<pad>"}
        files += [("special_tokens_map.json", special), ("tokenizer_config.json", {
            **special, "tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": hf_cfg["max_position_embeddings"]})]
    for name, obj in files:
        write_json(os.path.join(tmp, name), obj)
    shutil.rmtree(path, ignore_errors=True)
    os.replace(tmp, path)


def load_model(path):
    """(HF config, synth.json (None if absent), fp32 weights on the GPU) of a model directory."""
    weights = {k: v.float() for k, v in load_file(os.path.join(path, "model.safetensors"), device=torch.cuda.current_device()).items()}
    synth = os.path.join(path, "synth.json")
    return read_json(os.path.join(path, "config.json")), read_json(synth) if os.path.exists(synth) else None, weights


@fused
def rms(x, w, eps):
    h = x.float()
    return w * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


@fused
def rotate(x, cos, sin):
    x1, x2 = x.chunk(2, -1)
    return x * cos + torch.cat([-x2, x1], -1) * sin


def rope(c, d):
    """HF's rotary inverse frequencies (d / 2,) and cos / sin scale for rope_scaling None or YaRN (transformers
    _compute_yarn_parameters: beta_fast 32, beta_slow 1, truncated correction range, attention factor 0.1 ln(factor) + 1)."""
    theta, s = c["rope_theta"], c.get("rope_scaling")
    if s is None:
        return 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.int64).float() / d)), 1.0
    assert s.get("rope_type", s.get("type")) == "yarn" and set(s) <= {"type", "rope_type", "factor", "original_max_position_embeddings"}, s
    factor, orig = s["factor"], s["original_max_position_embeddings"]
    dim = lambda rotations: d * math.log(orig / (rotations * 2 * math.pi)) / (2 * math.log(theta))
    low, high = max(math.floor(dim(32)), 0), min(math.ceil(dim(1)), d - 1)
    ramp = ((torch.arange(d // 2, dtype=torch.float32) - low) / ((high - low) or 0.001)).clamp(0, 1)
    pos_freqs = theta ** (torch.arange(0, d, 2, dtype=torch.int64).float() / d)
    return 1.0 / (factor * pos_freqs) * ramp + 1.0 / pos_freqs * (1 - ramp), 0.1 * math.log(factor) + 1.0


class Qwen2:
    """The HF Qwen2ForCausalLM / Qwen3ForCausalLM forward (tied embeddings, no sliding window) on a dict of weights in HF
    names. Qwen3: no q/k/v biases, an RMSNorm over each head of q and k before the rotary, head_dim from the config, YaRN."""

    def __init__(self, c):
        assert c["model_type"] in ("qwen2", "qwen3") and c["tie_word_embeddings"] and c["hidden_act"] == "silu"
        assert not c["use_sliding_window"] and not c.get("attention_bias")
        assert c["model_type"] == "qwen3" or (c["rope_scaling"] is None and c.get("head_dim") is None)
        self.c, self.nl, self.eps, self.qk_norm = c, c["num_hidden_layers"], c["rms_norm_eps"], c["model_type"] == "qwen3"
        self.h, self.kvh = c["num_attention_heads"], c["num_key_value_heads"]
        self.d, self.rep = c.get("head_dim") or c["hidden_size"] // self.h, self.h // self.kvh
        inv_freq, self.att = rope(c, self.d)
        self.inv_freq = inv_freq.cuda()
        self.fast = False  # train_logprobs runs forward with ops' kernels

    def forward(self, w, ids, pos, attend, fast=False):
        """Final-norm hidden states (N, T, H) of ids (N, T) at positions pos (T,) (or (N, T): per row); attend(i, q, k, v)
        is layer i's attention on the rotated q (N, h, T, d) and k, v (N, kvh, T, d), returning (N, h, T, d).
        fast (positions (T,)): the norms, the rotations and the MLP's gate by ops' one-pass kernels, for a training
        batch's tensors (the same values up to rounding; q, k, v are then views of (N, T, heads, d))."""
        x = F.embedding(ids, w["model.embed_tokens.weight"])
        f = pos.float()[..., None] * self.inv_freq
        emb = torch.cat([f, f], -1)
        cos, sin = emb.cos(), emb.sin()
        if self.att != 1.0:
            cos, sin = cos * self.att, sin * self.att
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        norm = ops.norm if fast else rms
        # per-row positions: (N, 1, T, d), expanded to each q / k (the fused kernels do not broadcast a size-1 dimension)
        rot = (lambda y: rotate(y, cos[:, None].expand_as(y), sin[:, None].expand_as(y))) if pos.ndim == 2 else \
            (lambda y: rotate(y, cos, sin))
        for i in range(self.nl):
            p = f"model.layers.{i}."
            hs = norm(x, w[p + "input_layernorm.weight"], self.eps)
            heads = lambda name, n: F.linear(hs, w[p + f"self_attn.{name}.weight"], w.get(p + f"self_attn.{name}.bias")
                                             ).unflatten(-1, (n, self.d))  # (N, T, n, d)
            if fast:
                qk = lambda name, n: ops.norm_rotate(heads(name + "_proj", n), w[p + f"self_attn.{name}_norm.weight"] if self.qk_norm
                                                     else None, self.eps, cos, sin).transpose(1, 2)
                q, k, v = qk("q", self.h), qk("k", self.kvh), heads("v_proj", self.kvh).transpose(1, 2)
            else:
                q, k, v = (heads(name, n).transpose(1, 2) for name, n in (("q_proj", self.h), ("k_proj", self.kvh), ("v_proj", self.kvh)))
                if self.qk_norm:
                    q, k = rms(q, w[p + "self_attn.q_norm.weight"], self.eps), rms(k, w[p + "self_attn.k_norm.weight"], self.eps)
                q, k = rot(q), rot(k)
            o = attend(i, q, k, v)
            x = x + F.linear(o.transpose(1, 2).flatten(2), w[p + "self_attn.o_proj.weight"])
            hs = norm(x, w[p + "post_attention_layernorm.weight"], self.eps)
            gate, up = F.linear(hs, w[p + "mlp.gate_proj.weight"]), F.linear(hs, w[p + "mlp.up_proj.weight"])
            x = x + F.linear(ops.swiglu(gate, up) if fast else F.silu(gate) * up, w[p + "mlp.down_proj.weight"])
        return norm(x, w["model.norm.weight"], self.eps)

    def logits(self, w, hidden):
        return F.linear(hidden, w["model.embed_tokens.weight"])

    def heads(self, x):
        """kv heads repeated for the query heads (HF repeat_kv; SDPA's enable_gqa has a less precise backward)."""
        return x.repeat_interleave(self.rep, 1)

    def causal(self, kv=None):
        """Causal self-attention; also keeps each layer's (k, v) in the list kv, if given."""
        def attend(i, q, k, v):
            if kv is not None:
                kv.append((k, v))
            return F.scaled_dot_product_attention(q, self.heads(k), self.heads(v), is_causal=True)
        return attend

    def train_logprobs(self, w, prompts, resp, n, plen=None, lens=None, full=False):
        """log pi (float32, (rows, r)) of resp (rows, r) given the G prompts, n rows each: each prompt runs once, every row
        runs its response against its prompt's cache (verl actor/prefix_forward.py). The log-softmax is taken in fp32.
        full: the whole next-token distribution at each response position instead, (rows, r, vocab).
        n may also be each row's prompt ((rows,) indices: any rows of the prompts, in any order).
        plen (G,): right-padded prompts of these lengths; the shared prefix is the shortest one, and each row's response
        follows the rest of its prompt. lens (rows,): with plen, the rows' response lengths (the forward is as wide as the
        longest rest of a prompt and response; the log-probs past a row's length are not its own)."""
        each = (lambda x: x.repeat_interleave(n, 0)) if isinstance(n, int) else (lambda x: x[n])
        if plen is not None:
            Lc, r = int(plen.min()), resp.shape[1]
            tail = each(plen - Lc)
            width = int(tail.max()) + r if lens is None else int((tail + lens).max())
            j = torch.arange(width, device=resp.device)[None]
            rows = each(prompts)
            cont = torch.where(j < tail[:, None], rows.gather(1, (Lc + j).clamp(max=rows.shape[1] - 1).expand(len(rows), -1)),
                               resp.gather(1, (j - tail[:, None]).clamp(0, r - 1)))
            at = (tail[:, None] + torch.arange(r, device=resp.device)).clamp(max=width - 1)
            out = self.train_logprobs(w, prompts[:, :Lc], cont, n, full=full)
            return out.gather(1, at[..., None].expand(-1, -1, out.shape[2]) if full else at)
        G, Lp = prompts.shape
        r = resp.shape[1]
        kv = []
        hidden = self.forward(w, prompts, torch.arange(Lp, device=prompts.device), self.causal(kv), self.fast)
        first = each(self.logits(w, hidden[:, -1:]))  # predicts response token 0
        mask = causal_lower_right(r - 1, Lp + r - 1)  # response token i sees the prompt and response tokens <= i

        def attend(i, q, k, v):
            k = torch.cat([each(kv[i][0]), k], 2)
            v = torch.cat([each(kv[i][1]), v], 2)
            return F.scaled_dot_product_attention(q, self.heads(k), self.heads(v), attn_mask=mask)

        hidden = self.forward(w, resp[:, :-1], torch.arange(Lp, Lp + r - 1, device=prompts.device), attend, self.fast)
        logits = torch.cat([first, self.logits(w, hidden)], 1)
        logp = logits.float().log_softmax(-1)
        return logp if full else logp.gather(-1, resp[..., None]).squeeze(-1)


@fused
def sample(logits, noise, done, pad):
    """A draw from softmax(logits) (Gumbel-max on Exp(1) noise; pad for finished rows), its log-prob and the entropy."""
    logp = logits.log_softmax(-1)
    tok = torch.where(done, pad, torch.argmax(logits - noise.clamp_min(1e-30).log(), -1))
    return tok, logp.gather(1, tok[:, None]).squeeze(1), -(logp.exp() * logp).sum(-1)


@fused
def merge_scores(sr, lse_p, future):
    """Response-part attention weights and the prompt part's share, for one softmax over prompt and response scores."""
    sr = sr.float().masked_fill(future, float("-inf"))
    lse = torch.logaddexp(lse_p, sr.logsumexp(-1))
    return (sr - lse[..., None]).exp().to(torch.float16), (lse_p - lse).exp()


@fused
def merge_outputs(op, share, orr):
    return (op.float() * share[..., None] + orr.float()).to(torch.float16)


class Decoder:
    """Sampling at temperature 1 from fp16 weights with one KV cache per prompt shared by its n rows (verl
    rollout/prefix_decode.py). Rows of a group read the prompt cache once per step; each row's own cache holds its
    generated tokens. Decoding runs in segments of SEG tokens with fixed shapes: the step is captured as a CUDA graph and
    replayed, sampling included (Gumbel-max); each segment's first step runs eagerly as the warm-up. At each segment boundary the
    layout drops finished rows (and groups with none left) when that removes at least 1 - COMPACT_KEEP_FRAC of it.
    Attention to the prompt is a fused flash-attention call per group; it merges with the attention to the row's own tokens
    through the log-sum-exp (one softmax over both). The response caches grow GROW slots at a time as the layout's
    responses do, so every prompt decodes in one layout while the caches fit in mem_gb; when growing would pass it, the
    layout's last groups move to host memory and resume, from the same step, once the others finish.

    refill (continuous batching): one layout holds as many groups as fit in mem_gb at the full response width, each
    prompt split into groups of gcd(n, refill_rows) rows that each hold a copy of its prompt cache. At segment
    boundaries, once REFILL_FRAC of the groups are finished, they are dropped (the rest move to the front of the caches,
    in order) and the next prompts' groups are appended, starting from that step: each group has its own response slot
    (step - its start), and groups are in admission order, so their ages do not increase along the layout. Attention
    reads each run of groups (at most READ_BUCKETS runs, the fewest slots in all) up to its oldest group's slots in the
    segment. The rows' distribution is that of the chunked layout; only the random draws differ.

    rows (the row layout): every row has its own response cache, and the layout drops the finished rows at a segment
    boundary once the unfinished ones are at most ROWS_KEEP_FRAC of it, and before every growth of the caches: the steps
    read the unfinished rows' caches only (the grouped layout keeps as many rows of every group as its fullest group has
    unfinished). The prompt part runs on a grid of the prompts by their most rows left. admit: the response width at
    which the prompts of a chunk must fit in mem_gb. The grouped layout's default is the first width, GROW slots: every
    prompt that fits when decoding starts, the later ones moved to host memory as the caches grow. The row layout's
    default: the decoder's first chunk at the full width (it moves none), every later one (of this generate() and the
    next ones) at the most slots per row the chunk before it held (held, from _peak): as many prompts as fit through
    their decode, as long as their responses are (a chunk of longer ones moves its last prompts to host memory, as
    above). The rows' distribution is the same for every layout and chunking; only the draws differ.

    kernel: the caches are read by attn.read, one pass per layer over the prompts (each to its own length) and one over
    the rows' own caches, each row to its own slot and a finished row not at all (the tensor operations read every row
    of the layout to the segment's end, and every prompt to the longest's length), with float32 sums. The step then
    depends on the layout only through its tensors, so its graph is captured when the layout changes (a compaction, a
    growth) and replayed over the segments in between; the row layout then compacts between growths only once the
    unfinished rows are at most READ_KEEP_FRAC of it.

    With a script (multi-turn tasks, see generate) prompts are right-padded to their lengths and every row follows
    verl's multi-turn rollout (generate_multi_turn_sequences): after each sampled call token (the config's env_token_id)
    the row is fed its next environment reply, one token per step, then samples again; it finishes at EOS, at its last
    call, at a sampled pad (dropped), or once its sampled tokens reach `budget` or its context (prompt and every response
    token) reaches `max_ctx`."""

    def __init__(self, model, max_new, mem_gb, budget=None, max_ctx=None, refill=False, refill_rows=4, rows=False, admit=None,
                 kernel=False):
        assert not (refill and (rows or kernel))
        self.m, self.R, self.budget, self.max_ctx = model, max_new, budget, max_ctx
        self.refill, self.refill_rows, self.rows, self.admit, self.kernel = refill, refill_rows, rows, admit, kernel
        self.held = None  # the row layout: the slots per row its last chunk held at most (_peak)
        self.eos, self.pad, self.call = model.c["eos_token_id"], model.c["pad_token_id"], model.c.get("env_token_id")
        self.slots = -(-max_new // SEG) * SEG  # response cache slots: segments end on multiples of SEG (aligned widths)
        self.kv_bytes = 2 * 2 * model.nl * model.kvh * model.d  # fp16 K and V of one token, all layers
        self.mem = mem_gb * 2 ** 30
        self.side = torch.cuda.Stream()
        # one memory pool for every graph, so each capture reuses the memory the previous ones freed; a pool lives as long
        # as a graph in it, so the latest graph is kept
        self.pool, self.graph = torch.cuda.graph_pool_handle(), None

    @torch.no_grad()
    def generate(self, w, prompts, n, script=None):
        """Tokens (G n, R) (pad after EOS), and log pi and entropy (float32, (G n, R)) of each sampled token; row g n + j
        is sample j of prompt g. script: the task's per-prompt tensors plen (G,) (prompt lengths), env (G, K, F) and
        env_len (G, K) (reply k's tokens), turns (G,) (calls in a full answer); environment tokens come back + ENV, with
        log-prob and entropy 0."""
        if self.refill:
            return self._refill(w, prompts, n, script)
        G = len(prompts)
        Lp = int(script["plen"].max()) if script else prompts.shape[1]
        parts, i = [], 0
        while i < G:
            admit = self.admit or (self.held or self.slots if self.rows else GROW)
            chunk = self._fit(Lp, n, min(admit, self.slots), G - i)  # the prompts whose caches fit at that width
            if self.rows or self.admit:  # the rest in chunks of like size (the grouped default: full chunks, as before)
                chunk = -(-(G - i) // -(-(G - i) // chunk))
            cut = None if script is None else {k: v[i:i + chunk] for k, v in script.items()}
            parts.append(self._generate(w, prompts[i:i + chunk], n, cut))
            i += chunk
            if self.rows:
                self.held = self._peak(parts[-1][0])
        return tuple(torch.cat(x) for x in zip(*parts))

    def _peak(self, tok):
        """The cache slots per row the row layout held at most while it decoded tok (a chunk's rows), with ADMIT_MARGIN:
        the layout drops the finished rows before every growth, so after k growths it holds the rows longer than k GROW
        slots at k + 1 of them."""
        lens = (tok != self.pad).sum(1)
        k = torch.arange(-(-self.slots // GROW), device=tok.device)
        held = (lens[None] > k[:, None] * GROW).sum(1) * (k + 1) * GROW
        return max(GROW, int(ADMIT_MARGIN * held.max() / len(tok)) + 1)

    def _generate(self, w, prompts, n, script):
        m = self.m
        G, dev = len(prompts), prompts.device
        Lp = int(script["plen"].max()) if script else prompts.shape[1]
        prompts, B = prompts[:, :Lp], G * n
        kv = []
        hidden = m.forward(w, prompts, torch.arange(Lp, device=dev), m.causal(kv))
        last = script["plen"] - 1 if script else torch.full((G,), Lp - 1, device=dev)
        width = min(GROW, self.slots)
        # the response side: g groups of r rows (the row layout: every row a group of its own; its prompt is grid // c)
        g, r = (B, 1) if self.rows else (G, n)
        zeros = lambda: torch.zeros(g, m.kvh, r, width, m.d, dtype=kv[0][0].dtype, device=dev)  # 0 x unfilled = 0
        st = {"G": g, "n": r, "width": width, "rows": torch.arange(B, device=dev).view(g, r),
              "done": torch.zeros(g, r, dtype=torch.bool, device=dev),
              "Kp": [k.contiguous() for k, _ in kv], "Vp": [v.contiguous() for _, v in kv],
              "Kr": [zeros() for _ in kv], "Vr": [zeros() for _ in kv], "t": torch.zeros(1, dtype=torch.long, device=dev),
              "logits": m.logits(w, hidden[torch.arange(G, device=dev), last]).float().repeat_interleave(n, 0)}
        if self.rows:
            st.update(c=n, grid=torch.arange(B, device=dev))
        if self.kernel:  # the slots of each row's cache its step reads, and of each prompt's (its length)
            st.update(lens=torch.zeros(B, dtype=torch.int32, device=dev), plen=(last + 1).int())
        del kv  # Kp / Vp hold contiguous copies
        if script:  # per row (g, r, ...): position of the first response token, its replies, calls made, reply progress
            rows = lambda x: x.repeat_interleave(n, 0).view(g, r, *x.shape[1:]).contiguous()
            zero = lambda: torch.zeros(g, r, dtype=torch.long, device=dev)
            st.update(pos=rows(script["plen"]), env=rows(script["env"]), env_len=rows(script["env_len"]),
                      turns=rows(script["turns"]), calls=zero(), fpos=zero(), fleft=zero(), count=zero(),
                      pmask=(torch.arange(Lp, device=dev) >= script["plen"][:, None])[:, None, None, :])
        out = {"tok": torch.full((B, self.R), self.pad, device=dev), "logp": torch.zeros(B, self.R, device=dev),
               "ent": torch.zeros(B, self.R, device=dev)}
        step = self._script_step if script else self._step
        queue = [(st, 0)]  # layouts to decode and the step each resumes from
        while queue:
            st, t = queue.pop()
            self._to(st, dev)
            while t < self.R and not bool(st["done"].all()):
                t = self._segment(w, st, out, t, Lp, step, queue)
        return out["tok"], out["logp"], out["ent"]

    def _segment(self, w, st, out, t, Lp, step, queue):
        """Decode one segment of the layout st from step t (compacted, its caches grown to cover the segment, groups
        that would not fit moved to the queue); returns the step it reached."""
        W = (t // SEG + 1) * SEG  # the segment's end: response slots [0, W) cover its steps
        self._compact(st, W > st["width"])
        if W > st["width"]:
            width = min(self.slots, st["width"] + GROW)
            if "grid" in st:  # the first prompts whose caches (theirs and their rows' at this width) fit
                P = len(st["Kp"][0])
                rows = torch.bincount(st["grid"] // st["c"], minlength=P).cumsum(0)
                need = self.kv_bytes * (torch.arange(1, P + 1, device=rows.device) * Lp + rows * width)
                g = max(1, int((need <= self.mem).sum()))
                if g < P:
                    queue.append((self._split(st, g, int(rows[g - 1])), t))
            else:
                g = self._fit(Lp, st["n"], width, st["G"])
                if g < st["G"]:
                    queue.append((self._split(st, g, g), t))
            self._grow(st, width)
        return self._run(w, st, out, t, min(W, self.R), [(0, st["G"], W)], Lp, step)

    def _run(self, w, st, out, t, stop, buckets, Lp, step):
        """Decode the layout st from step t to stop (earlier once every row is done) with these attention read buckets
        (see _attend); returns the step it reached."""
        graph = st.get("graph")  # the read kernel: the graph of this layout's step, whatever the segment
        if graph is None:
            graph, t = self._capture(w, st, out, buckets, Lp, step), t + 1
            if "lens" in st:
                st["graph"] = graph
        return self._replay(graph, st, t, stop)

    def _capture(self, w, st, out, buckets, Lp, step):
        """One step of the layout, then the graph of its step."""
        self.side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.side):
            # the segment's first step eagerly, on the capture stream: compiles the kernels for the segment's shapes
            # (compaction can make a dimension 1, which recompiles) and warms up workspaces outside the capture
            step(w, st, out, buckets, Lp)
            graph = torch.cuda.CUDAGraph()  # raw capture: torch.cuda.graph() would gc + empty_cache per segment
            graph.capture_begin(pool=self.pool, capture_error_mode="thread_local")
            step(w, st, out, buckets, Lp)
            graph.capture_end()
        torch.cuda.current_stream().wait_stream(self.side)
        self.graph = graph
        return graph

    def _replay(self, graph, st, t, stop):
        while t < stop:
            graph.replay()
            t += 1
            if t % 8 == 0 and bool(st["done"].all()):
                break
        return t

    def _refill(self, w, prompts, n, script):
        """generate with continuous refill (see the class docstring). Finished groups stay (their rows sample pads) until
        a boundary where they are REFILL_FRAC of the layout or a group has decoded R slots (those leave too): every group
        decodes whole segments, so its slots stay below the cache width (out is cut to R)."""
        m, dev, P = self.m, prompts.device, len(prompts)
        Lp = int(script["plen"].max()) if script else prompts.shape[1]
        k = math.gcd(n, self.refill_rows)
        split = n // k  # groups per prompt
        cap = max(split, self._fit(Lp, k, self.slots, P * split))
        zeros = lambda *shape: torch.zeros(cap, m.kvh, *shape, m.d, dtype=w["model.embed_tokens.weight"].dtype, device=dev)
        st = {"G": 0, "n": k, "t": torch.zeros(1, dtype=torch.long, device=dev), "Kp": [zeros(Lp) for _ in range(m.nl)],
              "Vp": [zeros(Lp) for _ in range(m.nl)], "Kr": [zeros(k, self.slots) for _ in range(m.nl)],
              "Vr": [zeros(k, self.slots) for _ in range(m.nl)]}
        out = {"tok": torch.full((P * n, self.slots), self.pad, device=dev), "logp": torch.zeros(P * n, self.slots, device=dev),
               "ent": torch.zeros(P * n, self.slots, device=dev)}
        step = self._script_step if script else self._step
        t, nxt, begin = 0, 0, []  # the step, the next prompt to admit, the groups' start steps
        while True:
            if st["G"]:
                fin = st["done"].all(1).cpu() | (t - torch.tensor(begin) >= self.R)
                if fin.any() and (fin.sum() >= REFILL_FRAC * st["G"] or bool((t - begin[0]) >= self.R)):
                    self._drop(st, ~fin)
                    begin = [b for b, f in zip(begin, fin.tolist()) if not f]
            a = min(P - nxt, max((cap - st["G"]) // split, int(st["G"] == 0)))  # prompts admitted
            if a:
                self._admit(w, st, prompts[nxt:nxt + a], nxt, n, None if script is None else
                            {key: v[nxt:nxt + a] for key, v in script.items()}, Lp, t)
                nxt, begin = nxt + a, begin + [t] * (a * split)
            if not st["G"]:
                break
            t = self._run(w, st, out, t, t + SEG, self._buckets([t + SEG - b for b in begin]), Lp, step)
        return tuple(out[key][:, :self.R].contiguous() for key in ("tok", "logp", "ent"))

    def _admit(self, w, st, prompts, first, n, script, Lp, t):
        """Append the groups of these prompts (the first is prompt `first`), from step t: each prompt's n rows in
        consecutive groups of st["n"] rows, each group with a copy of the prompt cache."""
        m, dev, k, G, a = self.m, prompts.device, st["n"], st["G"], len(prompts)
        split = n // k
        kv = []
        hidden = m.forward(w, prompts[:, :Lp], torch.arange(Lp, device=dev), m.causal(kv))
        last = script["plen"] - 1 if script else torch.full((a,), Lp - 1, device=dev)
        new = slice(G, G + a * split)
        for i, (key, val) in enumerate(kv):
            st["Kp"][i][new], st["Vp"][i][new] = key.repeat_interleave(split, 0), val.repeat_interleave(split, 0)
            st["Kr"][i][new], st["Vr"][i][new] = 0, 0  # unfilled slots are 0 (0 x masked = 0)
        rows = lambda x: x.repeat_interleave(n, 0).view(a * split, k, *x.shape[1:])
        zero = lambda: torch.zeros(a * split, k, dtype=torch.long, device=dev)
        add = {"rows": torch.arange(first * n, (first + a) * n, device=dev).view(a * split, k),
               "done": torch.zeros(a * split, k, dtype=torch.bool, device=dev),
               "start": torch.full((a * split,), t, device=dev),
               "logits": m.logits(w, hidden[torch.arange(a, device=dev), last]).float().repeat_interleave(n, 0)}
        if script:
            add.update(pos=rows(script["plen"]), env=rows(script["env"]), env_len=rows(script["env_len"]),
                       turns=rows(script["turns"]), calls=zero(), fpos=zero(), fleft=zero(), count=zero(),
                       pmask=(torch.arange(Lp, device=dev) >= script["plen"][:, None])[:, None, None, :].repeat_interleave(split, 0))
        for key, x in add.items():
            st[key] = torch.cat([st[key], x]) if key in st else x
        st["G"] = G + a * split

    def _drop(self, st, keep):
        """Keep the groups where keep (host bool (G,)): they move to the front of the caches, in order."""
        idx = keep.nonzero().squeeze(1)
        a = int(idx.numel() if keep.all() else (~keep).nonzero()[0])  # the groups before the first dropped one stay
        idx = idx.to(st["t"].device)
        for key in ("Kp", "Vp", "Kr", "Vr"):
            for x in st[key]:
                x[a:len(idx)] = x[idx[a:]]
        for key, x in st.items():
            if key == "logits":
                st[key] = x.view(st["G"], st["n"], -1)[idx].flatten(0, 1)
            elif torch.is_tensor(x) and key != "t":  # (G, ...) row state, start, pmask
                st[key] = x[idx]
        st["G"] = len(idx)

    @staticmethod
    def _buckets(widths):
        """(g0, g1, W): at most READ_BUCKETS runs of the groups, of widths (non-increasing) slots read, each read at its
        first group's width, with the fewest slots read in all."""
        cuts = [i for i in range(len(widths)) if i == 0 or widths[i] != widths[i - 1]] + [len(widths)]

        @functools.cache
        def best(j, c):  # (slots, the runs' ends) of cuts[j:] in at most c runs
            if j == len(cuts) - 1:
                return 0, ()
            return min(((cuts[e] - cuts[j]) * widths[cuts[j]] + best(e, c - 1)[0], (e, *best(e, c - 1)[1]))
                       for e in (range(j + 1, len(cuts)) if c > 1 else [len(cuts) - 1]))
        ends = best(0, READ_BUCKETS)[1]
        return [(cuts[s], cuts[e], widths[cuts[s]]) for s, e in zip((0, *ends[:-1]), ends)]

    def _fit(self, Lp, n, width, G):
        """How many of G groups' caches (prompt and n rows of width response slots) fit in mem_gb (at least 1)."""
        return min(G, max(1, int(self.mem // (self.kv_bytes * (Lp + n * width)))))

    def _grow(self, st, width):
        """Widen the layout's response caches to width slots (a layer at a time)."""
        st.pop("graph", None)
        for key in ("Kr", "Vr"):
            for i, x in enumerate(st[key]):
                y = x.new_zeros(*x.shape[:3], width, x.shape[4])
                y[..., :x.shape[3], :] = x
                st[key][i] = y
        st["width"] = width

    def _split(self, st, p, g):
        """Move the layout's prompts from p on, its groups from g on (the grouped layout: p), into a new layout (its
        caches in host memory); st keeps the first ones."""
        n, out = st["n"], {"G": st["G"] - g, "n": st["n"], "width": st["width"], "t": st["t"].clone()}
        st.pop("graph", None)
        for key, x in st.items():
            cut = p if key in ("Kp", "Vp", "pmask", "plen") else g
            if key in ("Kp", "Vp", "Kr", "Vr"):  # a layer at a time: each old one is freed before the next copy
                out[key] = []
                for i, y in enumerate(x):
                    out[key].append(y[cut:].cpu())
                    x[i] = y[:cut].clone()
            elif key in ("logits", "lens"):
                out[key], st[key] = x[g * n:], x[:g * n]
            elif key == "grid":
                out[key], st[key] = x[g:] - p * st["c"], x[:g]
            elif torch.is_tensor(x) and key != "t":  # (G, n, ...) row state, pmask (prompts, ...)
                out[key], st[key] = x[cut:], x[:cut]
        if "grid" in st:
            out["c"] = st["c"]
        st["G"] = g
        return out

    def _to(self, st, dev):
        for key in ("Kp", "Vp", "Kr", "Vr"):
            st[key] = [x.to(dev) for x in st[key]]

    def _slots(self, st):
        """Each group's response slot at the current step (G,) (the step t, or t - its start with refill), and each row's."""
        s = st["t"] - st["start"] if "start" in st else st["t"].expand(st["G"])
        return s, s[:, None].expand(st["G"], st["n"]).reshape(-1)

    def _step(self, w, st, out, buckets, Lp):
        """Sample every row's token at its slot from the current logits, record it, then compute the logits after it."""
        t, rows, done = st["t"], st["rows"].view(-1), st["done"].view(-1)
        s, sr = self._slots(st)
        tok, logp, ent = sample(st["logits"], torch.empty_like(st["logits"]).exponential_(), done, self.pad)
        idx = (rows, sr)
        out["tok"].index_put_(idx, tok)
        out["logp"].index_put_(idx, logp)
        out["ent"].index_put_(idx, ent)
        done |= tok == self.eos
        if "lens" in st:
            st["lens"].copy_(torch.where(done, 0, sr + 1))
        hidden = self.m.forward(w, tok[:, None], (Lp + sr)[:, None], self._attend(st, s, buckets))
        st["logits"].copy_(self.m.logits(w, hidden[:, 0]).float())
        t += 1

    def _script_step(self, w, st, out, buckets, Lp):
        """_step for scripted rows: a row inside a reply takes its next reply token instead of a sample (every state
        update is in place: the step is replayed as a graph)."""
        t, rows, done = st["t"], st["rows"].view(-1), st["done"].view(-1)
        pos, env, env_len, turns, calls, fpos, fleft, count = (st[k].flatten(0, 1) for k in SCRIPT)
        s, sr = self._slots(st)
        r, K, F = torch.arange(len(rows), device=t.device), env.shape[1], env.shape[2]
        forcing = ~done & (fleft > 0)
        forced = env[r, (calls - 1).clamp(0, K - 1), fpos.clamp(max=F - 1)]  # the reply being fed
        done |= ~forcing & ((count >= self.budget) | (pos + sr >= self.max_ctx))
        tok, logp, ent = sample(st["logits"], torch.empty_like(st["logits"]).exponential_(), done | forcing, self.pad)
        live = ~done & ~forcing & (tok != self.pad)
        done |= ~forcing & (tok == self.pad)
        call = live & (tok == self.call)
        calls += call
        last = call & (calls >= turns)
        inject = call & ~last
        fleft.copy_(torch.where(inject, env_len[r, (calls - 1).clamp(0, K - 1)], fleft - forcing.long()))  # the next reply
        fpos.copy_(torch.where(inject, 0, fpos + forcing.long()))
        count += live
        done |= (live & (tok == self.eos)) | last
        idx = (rows, sr)
        out["tok"].index_put_(idx, torch.where(forcing, forced + ENV, tok))  # tok is the pad where not live
        out["logp"].index_put_(idx, torch.where(live, logp, 0.0))
        out["ent"].index_put_(idx, torch.where(live, ent, 0.0))
        if "lens" in st:
            st["lens"].copy_(torch.where(done, 0, sr + 1))
        hidden = self.m.forward(w, torch.where(forcing, forced, tok)[:, None], (pos + sr)[:, None], self._attend(st, s, buckets))
        st["logits"].copy_(self.m.logits(w, hidden[:, 0]).float())
        t += 1

    def _attend(self, st, s, buckets):
        """Attention of the layout's rows at their slots s (G,), written to the response caches first; buckets: (g0, g1, W),
        consecutive groups whose attention reads response slots [0, W) (slots up to each row's own)."""
        m, G, n = self.m, st["G"], st["n"]
        at = s[:, None, None, None, None]
        slot = at.expand(G, m.kvh, n, 1, m.d)

        grid = st.get("grid")  # the row layout: row j of prompt p is at p c + j of the (prompts, c) grid

        def attend(i, q, k, v):  # q (G n, h, 1, d); k, v (G n, kvh, 1, d); query head j reads kv head j // rep
            Kp, Vp, Kr, Vr = (st[key][i] if grid is not None and key[1] == "p" else st[key][i][:G] for key in ("Kp", "Vp", "Kr", "Vr"))
            Kr.scatter_(3, slot, k.reshape(G, n, m.kvh, 1, m.d).transpose(1, 2))
            Vr.scatter_(3, slot, v.reshape(G, n, m.kvh, 1, m.d).transpose(1, 2))
            qs = (q * m.d ** -0.5).reshape(G, n, m.kvh, m.rep, m.d).transpose(1, 2)  # (G, kvh, n, rep, d)
            o = []
            for g0, g1, W in buckets:
                qg, b = qs[g0:g1], g1 - g0
                if grid is None:
                    qp, kp, vp, pm, c = qg.reshape(b, m.kvh, n * m.rep, m.d), Kp[g0:g1], Vp[g0:g1], st.get("pmask", at)[g0:g1], n
                else:  # the rows' queries on the grid (the free places 0), prompt by prompt
                    c, kp, vp, pm = st["c"], Kp, Vp, st.get("pmask")
                    qp = qg.new_zeros(len(Kp) * c, m.kvh, m.rep, m.d).index_copy_(0, grid, qg.reshape(b, m.kvh, m.rep, m.d))
                    qp = qp.view(len(Kp), c, m.kvh, m.rep, m.d).transpose(1, 2).reshape(len(Kp), m.kvh, c * m.rep, m.d)
                if "lens" in st:  # prompt part: a prompt's c * rep queries over its own tokens, one pass
                    op, lse_p = (x.squeeze(2) for x in attn.read(qp.unsqueeze(2), kp.unsqueeze(2), vp.unsqueeze(2), st["plen"]))
                elif "pmask" in st:  # right-padded prompts: the scores of each group's padding masked out
                    sp = (qp @ kp.transpose(-1, -2)).float().masked_fill(pm, float("-inf"))
                    lse_p = sp.logsumexp(-1)
                    op = (sp - lse_p[..., None]).exp().to(vp.dtype) @ vp
                else:  # prompt part: a group's n * rep queries against its prompt keys, fused, with the log-sum-exp of the scores
                    op, lse_p = torch.ops.aten._scaled_dot_product_flash_attention(qp, kp, vp, scale=1.0)[:2]
                op, lse_p = op.unflatten(2, (c, m.rep)), lse_p.unflatten(2, (c, m.rep))  # (prompts, kvh, c, rep[, d])
                if grid is not None:  # back to the rows: (b, kvh, 1, rep[, d])
                    op, lse_p = (x.transpose(1, 2).flatten(0, 1)[grid].unsqueeze(2) for x in (op, lse_p))
                if "lens" in st:  # response part: each row's own tokens, continuing the prompt part's softmax
                    o.append(attn.read(qg, Kr, Vr, st["lens"], op, lse_p)[0])
                    continue
                # response part: each row's own tokens up to its slot; the two parts merge into one softmax (fp32)
                sr = qg @ Kr[g0:g1, ..., :W, :].transpose(-1, -2)  # (b, kvh, n, rep, W)
                pr, share = merge_scores(sr, lse_p, (torch.arange(W, device=s.device) > at[g0:g1]).expand_as(sr))
                o.append(merge_outputs(op, share, pr @ Vr[g0:g1, ..., :W, :]))
            o = o[0] if len(o) == 1 else torch.cat(o)
            return o.transpose(1, 2).reshape(G * n, m.h, 1, m.d)
        return attend

    def _compact(self, st, force=False):
        """Keep the unfinished rows (and as few finished ones as fill the layout) of the groups that have any; the row
        layout: the unfinished rows, and the prompts that have any (force: whenever a row has finished)."""
        done, G, n = st["done"], st["G"], st["n"]
        if "grid" in st:
            idx = (~done.view(-1)).nonzero().squeeze(1)
            if idx.numel() == G or not force and idx.numel() > (READ_KEEP_FRAC if "lens" in st else ROWS_KEEP_FRAC) * G:
                return
            st.pop("graph", None)
            keep, inv, counts = torch.unique_consecutive(st["grid"][idx] // st["c"], return_inverse=True, return_counts=True)
            st["c"] = int(counts.max())  # the grid: the kept prompts by their most rows left, each prompt's rows in order
            if "lens" in st:  # the kernel is compiled for the grid's width: powers of 2 only
                st["c"] = 1 << (st["c"] - 1).bit_length()
            st["grid"] = inv * st["c"] + torch.arange(len(idx), device=idx.device) - (counts.cumsum(0) - counts)[inv]
            for key in ("rows", "done", "logits", *(SCRIPT if "pmask" in st else ()), *(("lens",) if "lens" in st else ())):
                st[key] = st[key][idx]
            for key, sel in (("Kp", keep), ("Vp", keep), ("Kr", idx), ("Vr", idx)):  # a layer at a time, as below
                for i, x in enumerate(st[key]):
                    st[key][i] = x[sel]
            for key in ("pmask", "plen"):
                if key in st:
                    st[key] = st[key][keep]
            st["G"] = len(idx)
            return
        left = (~done).sum(1)
        keep = (left > 0).nonzero().squeeze(1)
        n_new = int(left.max())
        if keep.numel() * n_new > COMPACT_KEEP_FRAC * G * n:
            return
        st.pop("graph", None)
        sel = torch.argsort(done.int(), dim=1, stable=True)[keep, :n_new]  # unfinished rows first
        gi = keep[:, None]
        st["rows"], st["done"] = st["rows"][gi, sel], done[gi, sel]
        st["logits"] = st["logits"].view(G, n, -1)[gi, sel].flatten(0, 1)
        if "lens" in st:
            st["lens"] = st["lens"].view(G, n)[gi, sel].flatten()
        st["Kp"], st["Vp"] = [x[keep] for x in st["Kp"]], [x[keep] for x in st["Vp"]]
        for key in ("Kr", "Vr"):  # (G, kvh, n, slots, d), a layer at a time (each old one is freed before the next copy)
            for i, x in enumerate(st[key]):
                st[key][i] = x.transpose(1, 2)[gi, sel].transpose(1, 2).contiguous()
        if "plen" in st:
            st["plen"] = st["plen"][keep]
        if "pmask" in st:
            st["pmask"] = st["pmask"][keep]
            st.update({k: st[k][gi, sel] for k in SCRIPT})
        st["G"], st["n"] = keep.numel(), n_new


def response_mask(resp):
    """1 up to and including the first EOS (verl get_response_mask)."""
    e = (resp == EOS).int()
    return (e.cumsum(1) - e) == 0


def half(weights):
    return {k: p.detach().half() for k, p in weights.items()}


@torch.no_grad()
def judged(task, decoder, w, prompts, parsed, n, rows=16384):
    """Every judge outcome of n samples of each prompt ((len(prompts) n,) each; prompts parsed by task.parse, whose
    "script", if any, drives the decoder); prompts are sampled and judged about `rows` samples at a time (the judges'
    intermediates grow with the number of samples)."""
    outs, c, script = [], max(1, rows // n), parsed.get("script")
    for i in range(0, len(prompts), c):
        kw = {} if script is None else {"script": {k: v[i:i + c] for k, v in script.items()}}
        tok = decoder.generate(w, prompts[i:i + c], n, **kw)[0]
        idx = torch.arange(i, i + len(tok) // n, device=prompts.device).repeat_interleave(n)
        outs.append(task.judge(tok, parsed, idx))
    return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}


def evaluate(task, decoder, w, prompts, parsed, n, rows=16384):
    """Mean of every judge outcome over n samples of each prompt (see judged)."""
    return {k: v.mean().item() for k, v in judged(task, decoder, w, prompts, parsed, n, rows).items()}
