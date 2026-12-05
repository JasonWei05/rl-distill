"""The decode step's attention over the rows' own caches, per layer, on synthetic caches of a model's shape: the
decoder's operations (two batched matmuls and the fused merges, reading every row's first W slots) against one pass of
a kernel (attn.read: each row's keys then values streamed once, the softmax running, each row to its own length), in
ms per call and GB/s of cache read, and the two outputs' difference.

    python bench/bench_attend.py --rep 2 --rows 2048 --widths 256 1024 2048
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory

import attn
import model

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--rep", type=int, nargs="+", default=[2, 3], help="query heads per kv head (50m: 2; 100m, 200m: 3)")
ap.add_argument("--kvh", type=int, default=4)
ap.add_argument("--d", type=int, default=128)
ap.add_argument("--rows", type=int, nargs="+", default=[2048])
ap.add_argument("--widths", type=int, nargs="+", default=[256, 1024, 2048])
ap.add_argument("--slack", type=int, default=0, help="allocated slots past the ones read")
ap.add_argument("--blocks", type=int, nargs="+", default=[32, 64, 128])
ap.add_argument("--warps", type=int, nargs="+", default=[4])
ap.add_argument("--reps", type=int, default=20)
a = ap.parse_args()
torch.manual_seed(0)


def timed(f):
    for _ in range(3):
        out = f()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(a.reps):
        out = f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / a.reps, out


for rep in a.rep:
    for B in a.rows:
        for W in a.widths:
            kvh, d = a.kvh, a.d
            K = (0.5 * torch.randn(B, kvh, 1, W + a.slack, d, device="cuda")).half()
            V = (0.5 * torch.randn(B, kvh, 1, W + a.slack, d, device="cuda")).half()
            q = (torch.randn(B, kvh, 1, rep, d, device="cuda") * d ** -0.5).half()
            op = torch.randn(B, kvh, 1, rep, d, device="cuda").half()
            lse_p = (4 + torch.randn(B, kvh, 1, rep, device="cuda")).float()
            future = torch.zeros(B, kvh, 1, rep, W, dtype=torch.bool, device="cuda")
            gb = 2 * B * kvh * W * d * 2 / 1e9

            def ref():
                sr = q @ K[..., :W, :].transpose(-1, -2)
                pr, share = model.merge_scores(sr, lse_p, future)
                return model.merge_outputs(op, share, pr @ V[..., :W, :])
            t, o = timed(ref)
            print(f"ATTEND rep {rep} rows {B} W {W}: ops {1e3 * t:.2f} ms {gb / t:.0f} GB/s", flush=True)
            lens = torch.full((B,), W, dtype=torch.int32, device="cuda")
            for block in a.blocks:
                for warps in a.warps:
                    f = lambda: attn.read(q, K, V, lens, op, lse_p, block=block, warps=warps)
                    t, (o2, _) = timed(f)
                    diff = (o2.view_as(o).float() - o.float()).abs()
                    print(f"ATTEND rep {rep} rows {B} W {W}: kernel block {block} warps {warps} {1e3 * t:.2f} ms {gb / t:.0f} GB/s, "
                          f"|o - ops| mean {diff.mean():.1e} max {diff.max():.1e} (|o| mean {o.float().abs().mean():.2f})", flush=True)
            # rows of different lengths: the kernel reads each row's own slots
            lens = torch.randint(0, W + 1, (B,), device="cuda").int()
            f = lambda: attn.read(q, K, V, lens, op, lse_p, block=a.blocks[0], warps=a.warps[0])
            t, (o2, lse2) = timed(f)
            o = attn.read_reference(q, K, V, lens, op, lse_p)[0]
            diff = (o2.float() - o.float()).abs()
            print(f"ATTEND rep {rep} rows {B} W {W}: kernel ragged {1e3 * t:.2f} ms {lens.sum().item() * kvh * 2 * d * 2 / 1e9 / t:.0f} GB/s, "
                  f"|o - reference| mean {diff.mean():.1e} max {diff.max():.1e}", flush=True)
            del K, V
            torch.cuda.empty_cache()
