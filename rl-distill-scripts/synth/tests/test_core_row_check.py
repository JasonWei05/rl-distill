"""datagen/row_check.py against pretrain.Games and corpus.packed on a small corpus."""
import json

import numpy as np
import pytest

import pretrain
from corpus import Corpus, packed
from datagen import row_check


def test_rows_needed_are_the_rows_packed_needs(tmp_path):
    """Per step the count is the fewest rows corpus.packed takes the step's games in (one fewer fails), over the steps
    inside a part and those that straddle two; a run's tokens bound the steps counted."""
    rng = np.random.default_rng(0)
    cfg = {"name": "toy", "corpus": {"vocab": 81, "bos": 0, "eos": 1},
           "pretrain": {"context": 64, "batch": 8, "step_tokens": 400, "data_seed": 3}}
    sizes = []
    for k in range(3):
        games = [np.r_[0, rng.integers(2, 81, rng.integers(3, 90)), 1].astype(np.uint8) for _ in range(120)]
        np.save(tmp_path / f"train-{k:04d}.npy", np.concatenate(games))
        sizes.append(sum(map(len, games)))
    np.save(tmp_path / "val.npy", np.zeros(4, np.uint8))
    (tmp_path / "meta.json").write_text(json.dumps({"config": cfg, "parts": sizes, "val": 4}))
    c = Corpus(str(tmp_path))
    g, steps = pretrain.Games.__new__(pretrain.Games), sum(sizes) // 400
    g.parts, g.bos, g.batch, g.context, g.step_tokens, g.seed = c.parts, 0, 8, 64, 400, 3
    g.ends, g.memo = np.cumsum(sizes), (None, None)
    want = {}
    for step in range(1, steps + 1):
        seqs = [c.parts[k][s:s + min(n, 64)] for k, s, n in g.index(step)]
        need = row_check.rows_needed([len(s) for s in seqs], 64)
        packed(seqs, 64, need, 0)
        if need > 1:
            with pytest.raises(AssertionError):
                packed(seqs, 64, need - 1, 0)
        want[need] = want.get(need, 0) + 1
    got, half = row_check.check(str(tmp_path), [(400, 8, sum(sizes)), (400, 8, 400 * (steps // 2))], workers=2)
    assert dict(got) == want and sum(got.values()) == steps
    assert sum(half.values()) == steps // 2
