"""Teacher traces for forward-KL distillation (fkl.py): one temperature-1 sample of each prompt from a teacher model.

The train prompts come from the rl split of each band's dataset, --n-train in all (at least one per band), an equal
share per band (the first bands take the remainder): a share up to the split's size is drawn without replacement; a
larger one takes every prompt equally often and the rest of the share without replacement. Every rlval prompt of every
band is a validation prompt. Each row is one sample with the datasets' decode settings (chess: the environment's replies
fed after each call).

Writes to --out, readable as a data.Dataset:
  train.npy, val.npy  (N, prompt_len + R) uint8: the dataset's prompt row, then the sampled response (environment
                      tokens + ENV, pad after)
  meta.json           the datasets' config, prompt_len and width, the teacher; per split, each band's rows [first, count]
                      and source rows, and the teacher's mean score

    python fkl_traces.py --teacher <model dir> --data <b1 dir> <b2 dir> <b3 dir> --n-train 64000 --gpus 4 --out <dir>
"""

import argparse
import os

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from data import Dataset, same_build
from files import read_json, write_json
from model import Decoder, Qwen2, half, load_model

CHUNK = 4096  # prompts per generate call (the decoder splits them further to fit its cache budget)


def shares(total, parts):
    """total split into `parts` near-equal counts, the first ones taking the remainder."""
    return [total // parts + (i < total % parts) for i in range(parts)]


def draw(rng, size, n):
    """n row indices of a split of `size` rows: each row n // size times, then n % size rows without replacement."""
    return np.sort(np.concatenate([np.repeat(np.arange(size), n // size), rng.choice(size, n % size, replace=False)]))


@torch.no_grad()
def sample_part(args):
    """One response per prompt ((N, R) uint8) and the judge's scores ((N,) float32), as numpy arrays, sampled on one GPU."""
    gpu, teacher, data, mem_gb, seed, prompts = args
    torch.cuda.set_device(gpu)
    torch.manual_seed(seed)
    d = Dataset(data)
    hf, _, weights = load_model(teacher)
    w, task = half(weights), d.task
    decoder = Decoder(Qwen2(hf), **{**d.cfg["decode"], "mem_gb": mem_gb, "rows": True, "kernel": True})
    tokens, scores = [], []
    for i in range(0, len(prompts), CHUNK):
        p = torch.from_numpy(prompts[i:i + CHUNK]).cuda().long()
        parsed = task.parse(p)
        tok = decoder.generate(w, p, 1, script=parsed["script"])[0]
        scores.append(task.judge(tok, parsed, torch.arange(len(p), device="cuda"))["score"].cpu())
        tokens.append(tok.to(torch.uint8).cpu())
        print(f"gpu {gpu}: {i + len(p)} / {len(prompts)} sampled", flush=True)
    width = max(t.shape[1] for t in tokens)
    return torch.cat([F.pad(t, (0, width - t.shape[1])) for t in tokens]).numpy(), torch.cat(scores).numpy()


def sample(prompts, a):
    """sample_part over the prompts (N, prompt_len) uint8, split into one part per GPU (each with its own seed)."""
    parts = np.array_split(prompts, a.gpus)
    jobs = [(g, a.teacher, a.data[0], a.mem_gb, a.seed * 1000 + g, part) for g, part in enumerate(parts)]
    with mp.get_context("spawn").Pool(a.gpus) as pool:
        out = pool.map(sample_part, jobs)
    width = max(resp.shape[1] for resp, _ in out)
    return np.concatenate([np.pad(resp, ((0, 0), (0, width - resp.shape[1]))) for resp, _ in out]), \
        np.concatenate([score for _, score in out])


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, help="model dir")
    ap.add_argument("--data", nargs="+", required=True, help="one dataset dir per band (rl and rlval splits)")
    ap.add_argument("--n-train", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem-gb", type=float, default=60.0, help="the sampler's KV-cache budget")
    ap.add_argument("--gpus", type=int, default=1, help="sample on this many GPUs (the visible ones), a share each")
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    assert a.n_train >= len(a.data), "--n-train below the number of bands: a band would have no train prompt"
    datasets = [Dataset(d) for d in a.data]
    first = datasets[0]
    assert all(same_build(d.cfg, first.cfg) and d.prompt_len == first.prompt_len for d in datasets), "datasets differ"
    synth = read_json(os.path.join(a.teacher, "synth.json"))
    assert same_build(synth["config"], first.cfg), "the teacher was trained on another dataset config"
    rng = np.random.default_rng(a.seed)

    os.makedirs(a.out, exist_ok=True)
    splits, width = {}, 0
    for split, counts in (("train", shares(a.n_train, len(datasets))), ("val", [None] * len(datasets))):
        prompts, bands, row = [], {}, 0
        for d, n in zip(datasets, counts):
            source = "rl" if split == "train" else "rlval"
            rows = d.split(source)
            idx = np.arange(len(rows)) if n is None else draw(rng, len(rows), n)
            prompts.append(rows[idx, :d.prompt_len])
            bands[d.meta["splits"][source]["band"]] = {"rows": [row, len(idx)], "source": d.path, "split": source,
                                                       "indices": idx.tolist()}
            row += len(idx)
        prompts = np.concatenate(prompts)
        resp, score = sample(prompts, a)
        width = max(width, first.prompt_len + resp.shape[1])
        np.save(os.path.join(a.out, f"{split}.npy"), np.concatenate([prompts, resp], 1))
        for b in bands.values():
            i, n = b["rows"]
            b["teacher_score"] = float(score[i:i + n].mean())
        splits[split] = {"n": len(prompts), "groups": {k: v["rows"] for k, v in bands.items()}, "bands": bands}
        print(split, {k: round(v["teacher_score"], 4) for k, v in bands.items()}, flush=True)

    write_json(os.path.join(a.out, "meta.json"), {"config": first.cfg, "prompt_len": first.prompt_len, "width": width,
                                                  "teacher": a.teacher, "seed": a.seed, "splits": splits})


if __name__ == "__main__":
    main()
