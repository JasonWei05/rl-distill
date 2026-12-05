"""The decoder's cache read as one kernel: for every cache (a row's keys and values of one kv head, (slots, d) each), its
queries' attention over the cache's first `len` slots in one pass (the keys then the values of a block of slots at a
time, the softmax running as in flash attention), continuing from a given start (the attention over the prompt)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _read(q_ptr, k_ptr, v_ptr, len_ptr, o0_ptr, lse0_ptr, o_ptr, lse_ptr, cache_stride,
          M: tl.constexpr, BM: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, KVH: tl.constexpr, N: tl.constexpr,
          START: tl.constexpr):
    pid = tl.program_id(0)  # cache (g, kv head, j) of a (groups, KVH, N) layout; its row is g N + j
    n = tl.load(len_ptr + (pid // (KVH * N)) * N + pid % N)
    offs_m, offs_d = tl.arange(0, BM), tl.arange(0, D)
    rows = offs_m < M  # the queries; the rest of the BM rows are padding (a dot product needs 16)
    at = pid * M * D + offs_m[:, None] * D + offs_d[None, :]
    q = tl.load(q_ptr + at, mask=rows[:, None], other=0.0)
    if START:  # continue the softmax of a part already attended: its output, and its scores' log-sum-exp as the maximum
        acc = tl.load(o0_ptr + at, mask=rows[:, None], other=0.0).to(tl.float32)
        m_i = tl.load(lse0_ptr + pid * M + offs_m, mask=rows, other=0.0).to(tl.float32)
    else:
        acc = tl.zeros([BM, D], dtype=tl.float32)
        m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.full([BM], 1.0, dtype=tl.float32)
    cache = pid.to(tl.int64) * cache_stride
    for start in range(0, n, BN):
        offs_n = start + tl.arange(0, BN)
        valid = offs_n < n
        slot = cache + offs_n[:, None] * D + offs_d[None, :]
        k = tl.load(k_ptr + slot, mask=valid[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k))
        qk = tl.where(valid[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_ptr + slot, mask=valid[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
        m_i = m_new
    tl.store(o_ptr + at, (acc / l_i[:, None]).to(o_ptr.dtype.element_ty), mask=rows[:, None])
    tl.store(lse_ptr + pid * M + offs_m, m_i + tl.log(l_i), mask=rows)


def read(q, K, V, lens, o0=None, lse0=None, block=64, warps=4):
    """(o, lse): the attention of the scaled queries q (G, kvh, n, M, d: M per cache) over the first lens (G n,) (int32,
    row g n + j) slots of their caches K, V (G, kvh, n, slots, d, contiguous), merged with a part already attended, if
    given: its output o0 (as q) and the log-sum-exp lse0 (G, kvh, n, M) of its scores. o in q's type, lse float32; a
    row of length 0 keeps o0 and lse0 (0 and -inf). Slots past a row's length are not read."""
    G, kvh, n, M, d = q.shape
    assert K.is_contiguous() and V.is_contiguous() and K.shape[:3] == q.shape[:3] and lens.dtype == torch.int32
    q = q.contiguous()  # the output takes its layout (empty_like keeps a view's strides)
    o, lse = torch.empty_like(q), torch.empty(G, kvh, n, M, dtype=torch.float32, device=q.device)
    o0, lse0 = (q, lse) if o0 is None else (o0.contiguous(), lse0.float().contiguous())
    _read[(G * kvh * n,)](q, K, V, lens, o0, lse0, o, lse, K.shape[3] * d, M=M, BM=max(16, triton.next_power_of_2(M)), D=d,
                          BN=block, KVH=kvh, N=n, START=o0 is not q, num_warps=warps)
    return o, lse


def read_reference(q, K, V, lens, o0=None, lse0=None, block=None, warps=None):
    """read in tensor operations (float32 scores and sums): the kernel's reference, and its stand-in on the CPU."""
    G, kvh, n, M, d = q.shape
    live = torch.arange(K.shape[3], device=q.device) < lens.view(G, 1, n, 1, 1)  # (G, 1, n, 1, slots)
    s = (q.float() @ K.float().transpose(-1, -2)).masked_fill(~live, float("-inf"))
    o0, lse0 = (torch.zeros_like(q), s.new_full(s.shape[:-1], float("-inf"))) if o0 is None else (o0, lse0.float())
    lse = torch.logaddexp(lse0, s.logsumexp(-1))
    w = (s - lse[..., None]).exp().nan_to_num(0.0)  # a part of length 0 with no start: no weight
    o = o0.float() * (lse0 - lse).exp().nan_to_num(0.0)[..., None] + w @ V.float().masked_fill(~live.transpose(-1, -2), 0)
    return o.to(q.dtype), lse
