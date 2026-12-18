"""The model's RMS norm, rotary embedding and MLP gate (SwiGLU) for training, each as one pass over the tensor with its own backward
pass (model.rms and model.rotate are compiled for the decode step's small tensors: several passes each on a
micro-batch's). Same formulas and types as model.rms / model.rotate: float32 mean of squares, the normalized value cast
to the input's type before the weight; the rotation in the input's type. The weight's gradient is summed in float32.

    y = norm(x, w, eps)                       # model.rms(x, w, eps), x (..., D)
    y = norm_rotate(x, w, eps, cos, sin)      # model.rotate(model.rms(x, w, eps), cos, sin), x (N, T, heads, d), cos (T, d)
    y = norm_rotate(x, None, 0.0, cos, sin)   # model.rotate(x, cos, sin)
    y = swiglu(g, u)                          # F.silu(g) * u
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _norm(x_ptr, w_ptr, g_ptr, r_ptr, y_ptr, gw_ptr, n, eps, D: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr, BACK: tl.constexpr):
    """Rows [pid BR, (pid + 1) BR) of x (n, D): y = w (x r) with r = rsqrt(mean x^2 + eps) (kept in r_ptr); BACK: from
    the gradient g of y, the gradient of x (to y_ptr) and this block's part of the gradient of w (gw_ptr (blocks, D))."""
    pid = tl.program_id(0)
    rows, cols = pid * BR + tl.arange(0, BR), tl.arange(0, BD)
    ok = (rows[:, None] < n) & (cols[None, :] < D)
    at = rows[:, None].to(tl.int64) * D + cols[None, :]
    x = tl.load(x_ptr + at, mask=ok, other=0.0)
    w = tl.load(w_ptr + cols, mask=cols < D, other=0.0)
    h = x.to(tl.float32)
    if BACK:
        r = tl.load(r_ptr + rows, mask=rows < n, other=0.0)
        gy = tl.load(g_ptr + at, mask=ok, other=0.0).to(tl.float32)
        tl.store(gw_ptr + pid * D + cols, tl.sum(gy * (h * r[:, None]).to(x.dtype).to(tl.float32), axis=0), mask=cols < D)
        g = gy * w[None, :].to(tl.float32)
        s = tl.sum(g * h, axis=1) * r * r * r / D
        tl.store(y_ptr + at, (g * r[:, None] - h * s[:, None]).to(x.dtype), mask=ok)
    else:
        r = tl.rsqrt(tl.sum(h * h, axis=1) / D + eps)
        tl.store(r_ptr + rows, r, mask=rows < n)
        tl.store(y_ptr + at, (h * r[:, None]).to(x.dtype) * w[None, :], mask=ok)


@triton.jit
def _norm_rotate(x_ptr, w_ptr, cos_ptr, sin_ptr, g_ptr, r_ptr, y_ptr, gw_ptr, n, T, H, eps,
                 D: tl.constexpr, BH: tl.constexpr, BR: tl.constexpr, NORM: tl.constexpr, BACK: tl.constexpr):
    """_norm on the two halves of each row of x (n, D), then the rotation of row i by position (i // H) % T: y1 = z1 cos1
    - z2 sin1, y2 = z2 cos2 + z1 sin2 (z = the normalized x; NORM false: x)."""
    pid = tl.program_id(0)
    rows, c = pid * BR + tl.arange(0, BR), tl.arange(0, BH)
    half = c < D // 2
    ok = (rows[:, None] < n) & half[None, :]
    at = rows[:, None].to(tl.int64) * D + c[None, :]
    pos = ((rows // H) % T)[:, None] * D + c[None, :]
    f = tl.float32  # sums and products in float32, rounded to the input's type where model.rms / model.rotate hand over
    cos1, cos2 = tl.load(cos_ptr + pos, mask=ok, other=0.0).to(f), tl.load(cos_ptr + pos + D // 2, mask=ok, other=0.0).to(f)
    sin1, sin2 = tl.load(sin_ptr + pos, mask=ok, other=0.0).to(f), tl.load(sin_ptr + pos + D // 2, mask=ok, other=0.0).to(f)
    x1, x2 = tl.load(x_ptr + at, mask=ok, other=0.0), tl.load(x_ptr + at + D // 2, mask=ok, other=0.0)
    t = x1.dtype
    if NORM:
        w1, w2 = tl.load(w_ptr + c, mask=half, other=0.0).to(f), tl.load(w_ptr + c + D // 2, mask=half, other=0.0).to(f)
        h1, h2 = x1.to(f), x2.to(f)
    if BACK:
        g1, g2 = tl.load(g_ptr + at, mask=ok, other=0.0).to(f), tl.load(g_ptr + at + D // 2, mask=ok, other=0.0).to(f)
        z1, z2 = (g1 * cos1 + g2 * sin2).to(t), (g2 * cos2 - g1 * sin1).to(t)  # the gradient of z
        if NORM:
            r = tl.load(r_ptr + rows, mask=rows < n, other=0.0)
            tl.store(gw_ptr + pid * D + c, tl.sum(z1.to(f) * (h1 * r[:, None]).to(t).to(f), axis=0), mask=half)
            tl.store(gw_ptr + pid * D + c + D // 2, tl.sum(z2.to(f) * (h2 * r[:, None]).to(t).to(f), axis=0), mask=half)
            a1, a2 = z1.to(f) * w1[None, :], z2.to(f) * w2[None, :]
            s = (tl.sum(a1 * h1, axis=1) + tl.sum(a2 * h2, axis=1)) * r * r * r / D
            z1, z2 = (a1 * r[:, None] - h1 * s[:, None]).to(t), (a2 * r[:, None] - h2 * s[:, None]).to(t)
        tl.store(y_ptr + at, z1, mask=ok)
        tl.store(y_ptr + at + D // 2, z2, mask=ok)
    else:
        z1, z2 = x1.to(f), x2.to(f)
        if NORM:
            r = tl.rsqrt((tl.sum(h1 * h1, axis=1) + tl.sum(h2 * h2, axis=1)) / D + eps)
            tl.store(r_ptr + rows, r, mask=rows < n)
            z1, z2 = ((h1 * r[:, None]).to(t).to(f) * w1[None, :]).to(t).to(f), ((h2 * r[:, None]).to(t).to(f) * w2[None, :]).to(t).to(f)
        tl.store(y_ptr + at, (z1 * cos1 - z2 * sin1).to(t), mask=ok)
        tl.store(y_ptr + at + D // 2, (z2 * cos2 + z1 * sin2).to(t), mask=ok)


@triton.jit
def _swiglu(g_ptr, u_ptr, gy_ptr, y_ptr, y2_ptr, n, B: tl.constexpr, BACK: tl.constexpr):
    """y = silu(g) u on elements [pid B, (pid + 1) B) (silu in float32, the product in the inputs' type); BACK: from the
    gradient gy of y, the gradients of g (to y_ptr) and of u (to y2_ptr)."""
    at = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    ok = at < n
    g, u = tl.load(g_ptr + at, mask=ok, other=0.0), tl.load(u_ptr + at, mask=ok, other=0.0)
    h = g.to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-h))
    if BACK:
        gy = tl.load(gy_ptr + at, mask=ok, other=0.0)
        tl.store(y_ptr + at, ((gy * u).to(tl.float32) * (sig * (1.0 + h * (1.0 - sig)))).to(g.dtype), mask=ok)
        tl.store(y2_ptr + at, gy * (h * sig).to(g.dtype), mask=ok)
    else:
        tl.store(y_ptr + at, (h * sig).to(g.dtype) * u, mask=ok)


class SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, u):
        y = torch.empty_like(g)
        _swiglu[(-(-g.numel() // 4096),)](g, u, g, y, y, g.numel(), B=4096, BACK=False)
        ctx.save_for_backward(g, u)
        return y

    @staticmethod
    def backward(ctx, gy):
        g, u = ctx.saved_tensors
        gg, gu = torch.empty_like(g), torch.empty_like(g)
        _swiglu[(-(-g.numel() // 4096),)](g, u, gy.contiguous(), gg, gu, g.numel(), B=4096, BACK=True)
        return gg, gu


def swiglu(g, u):
    assert g.is_contiguous() and u.is_contiguous() and g.shape == u.shape
    return SwiGLU.apply(g, u)


def _blocks(n, D):
    BR = max(1, 4096 // triton.next_power_of_2(D))  # rows per program: about 4096 elements
    return BR, -(-n // BR)


class Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        D = x.shape[-1]
        n = x.numel() // D
        BR, blocks = _blocks(n, D)
        y, r = torch.empty_like(x), torch.empty(n, dtype=torch.float32, device=x.device)
        _norm[(blocks,)](x, w, x, r, y, r, n, eps, D=D, BD=triton.next_power_of_2(D), BR=BR, BACK=False)
        ctx.save_for_backward(x, w, r)
        return y

    @staticmethod
    def backward(ctx, g):
        x, w, r = ctx.saved_tensors
        D = x.shape[-1]
        n = x.numel() // D
        BR, blocks = _blocks(n, D)
        gx, gw = torch.empty_like(x), torch.empty(blocks, D, dtype=torch.float32, device=x.device)
        _norm[(blocks,)](x, w, g.contiguous(), r, gx, gw, n, 0.0, D=D, BD=triton.next_power_of_2(D), BR=BR, BACK=True)
        return gx, gw.sum(0).to(w.dtype), None


class NormRotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps, cos, sin):
        N, T, H, D = x.shape
        n = N * T * H
        BR, blocks = _blocks(n, D // 2)
        y, r = torch.empty_like(x), torch.empty(n if w is not None else 0, dtype=torch.float32, device=x.device)
        _norm_rotate[(blocks,)](x, x if w is None else w, cos, sin, x, r, y, r, n, T, H, eps, D=D, BH=triton.next_power_of_2(D // 2),
                                BR=BR, NORM=w is not None, BACK=False)
        ctx.save_for_backward(x, w, r, cos, sin)
        return y

    @staticmethod
    def backward(ctx, g):
        x, w, r, cos, sin = ctx.saved_tensors
        N, T, H, D = x.shape
        n = N * T * H
        BR, blocks = _blocks(n, D // 2)
        gx, gw = torch.empty_like(x), torch.empty(blocks if w is not None else 0, D, dtype=torch.float32, device=x.device)
        _norm_rotate[(blocks,)](x, x if w is None else w, cos, sin, g.contiguous(), r, gx, gw, n, T, H, 0.0, D=D,
                                BH=triton.next_power_of_2(D // 2), BR=BR, NORM=w is not None, BACK=True)
        return gx, None if w is None else gw.sum(0).to(w.dtype), None, None, None


def norm(x, w, eps):
    assert x.is_contiguous()
    return Norm.apply(x, w, eps)


def norm_rotate(x, w, eps, cos, sin):
    assert x.is_contiguous() and cos.is_contiguous() and sin.is_contiguous() and cos.shape == (x.shape[1], x.shape[3])
    return NormRotate.apply(x, w, eps, cos, sin)
