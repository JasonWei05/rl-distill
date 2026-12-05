"""ops.norm / ops.norm_rotate against model.rms / model.rotate at a training micro-batch's shapes: the outputs' and
gradients' differences, and ms per forward + backward.

    python bench/bench_ops.py --rows 48 --T 1700
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

import model
import ops

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--rows", type=int, default=48)
ap.add_argument("--T", type=int, default=1700)
ap.add_argument("--reps", type=int, default=20)
a = ap.parse_args()
torch.manual_seed(0)
N, T, eps = a.rows, a.T, 1e-6


def run(f, inputs, gy, reps):
    for _ in range(3):
        y = f()
        grads = torch.autograd.grad(y, inputs, gy)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        y = f()
        grads = torch.autograd.grad(y, inputs, gy)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps, y.detach(), grads


def report(name, old, new, perm=lambda z: z):
    (t0, y0, g0), (t1, y1, g1) = old, new
    rel = lambda u, v: ((perm(u).float() - v.float()).norm() / v.float().norm()).item()
    print(f"OPS {name}: model {1e3 * t0:.2f} ms, ops {1e3 * t1:.2f} ms ({t0 / t1:.2f}x); output max |diff| "
          f"{(perm(y1).float() - y0.float()).abs().max():.1e}, gradients rel diff " + ", ".join(f"{rel(u, v):.1e}" for u, v in zip(g1, g0)), flush=True)


for D in (512, 768):  # the hidden norms
    x = torch.randn(N, T, D, device="cuda").half().requires_grad_()
    w = (1 + 0.1 * torch.randn(D, device="cuda")).half().requires_grad_()
    gy = (torch.randn(N, T, D, device="cuda") * 1e-2).half()
    report(f"norm D {D}", run(lambda: model.rms(x, w, eps), [x, w], gy, a.reps), run(lambda: ops.norm(x, w, eps), [x, w], gy, a.reps))
d = 128
pos = torch.arange(T, device="cuda").float()[:, None] * (1.0 / (1e6 ** (torch.arange(0, d, 2, device="cuda").float() / d)))
cos, sin = torch.cat([pos, pos], -1).cos().half(), torch.cat([pos, pos], -1).sin().half()
for H in (4, 8, 12):  # k, q of the 50m, q of the 100m / 200m
    x = torch.randn(N, T, H, d, device="cuda").half().requires_grad_()
    w = (1 + 0.1 * torch.randn(d, device="cuda")).half().requires_grad_()
    gy = (torch.randn(N, T, H, d, device="cuda") * 1e-2).half()
    xt, gt = x.detach().transpose(1, 2).contiguous().requires_grad_(), gy.transpose(1, 2).contiguous()  # (N, H, T, d), as the model has it
    back = lambda z: z.transpose(1, 2) if z.ndim == 4 else z
    report(f"norm + rotate heads {H}", run(lambda: model.rotate(model.rms(xt, w, eps), cos, sin), [xt, w], gt, a.reps),
           run(lambda: ops.norm_rotate(x, w, eps, cos, sin), [x, w], gy, a.reps), back)
    report(f"rotate heads {H}", run(lambda: model.rotate(xt, cos, sin), [xt], gt, a.reps),
           run(lambda: ops.norm_rotate(x, None, 0.0, cos, sin), [x], gy, a.reps), back)
