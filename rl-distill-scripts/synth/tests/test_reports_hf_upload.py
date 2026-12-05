"""hf_upload.py's model cards from the page reports/chess_pretrain_report.py writes, and reports/cot410_results.py's
table, on hand-made run files. No S3: the scripts' aws calls are replaced."""

import argparse
import json
import subprocess
import types

import huggingface_hub
import pytest

import hf_upload
from pretrain import run_name
from reports import chess_pretrain_report, cot410_results

BANDS = ("B1", "B2", "B3", "B4", "B5")


def pretrain_cache(cache):
    """What chess_pretrain_report syncs, for: the 20m's 1B run at lr 4e-3 and at 8e-3 (its picked rate) and its 5B run,
    and the final SFT checkpoint's B1-B5 scores (noinj traces) of every size's 1B and 5B model."""
    for tokens, lr, loss in ((1e9, 4e-3, 0.6), (1e9, 8e-3, 0.54321), (5e9, 8e-3, 0.4987)):
        d = cache / run_name("20m", tokens, lr, 0)
        d.mkdir(parents=True)
        (d / "val.jsonl").write_text("".join(json.dumps({"step": s, "tokens": 256_000 * s, "val_loss": v}) + "\n"
                                             for s, v in ((10, 0.9), (int(tokens) // 256_000, loss))))
        (d / "DONE").write_text(json.dumps({"reason": "max_steps"}))
    score = {"all": {"pass@1": 0.5, "pass@16": 0.875},
             "groups": {b: {"pass@1": 0.9 - i / 10, "pass@16": 1 - i / 20} for i, b in enumerate(BANDS, 1)}}
    for size, lr in chess_pretrain_report.PICKED.items():
        for tokens in (1e9, 5e9):
            d = cache / "cot410" / "chess_cot410_noinj" / "sft_eval" / f"{run_name(size, tokens, lr, 0)}_sftlr{lr:g}"
            d.mkdir(parents=True)
            (d / "step1875.json").write_text(json.dumps(score))


def test_model_cards_from_the_pretraining_page(tmp_path, monkeypatch):
    cache, page, out, synced = tmp_path / "cache", str(tmp_path / "pretrain.html"), tmp_path / "hf", []
    pretrain_cache(cache)
    monkeypatch.setattr(chess_pretrain_report, "aws", synced.append)
    chess_pretrain_report.main(["--cache", str(cache), "--html", page, "--note", "ends a tag: </script>"])
    assert len(synced) == 4 and all(c[:3] == ["aws", "s3", "sync"] for c in synced)
    data = hf_upload.page_data(page)
    assert data["note"] == "ends a tag: </script>" and [s["key"] for s in data["sizes"]] == hf_upload.SIZES

    # every model already exported: stage only writes the cards
    arch = {"num_hidden_layers": 8, "hidden_size": 384, "num_attention_heads": 6, "num_key_value_heads": 2, "head_dim": 64,
            "intermediate_size": 1536, "rope_theta": 1e6, "max_position_embeddings": 4096}
    for repo, kind, _, _ in hf_upload.models():
        (out / repo).mkdir(parents=True)
        (out / repo / "model.safetensors").touch()
        (out / repo / "config.json").write_text(json.dumps({**arch, "vocab_size": 81 if kind == "pretrain" else 85}))
    nocot = {g: {"greedy": 12.3, "pass@1": 10.0, "pass@16": 45.6} for g in (*BANDS, "B1-B5")}

    def aws(*args):  # the pretrained models' no-CoT evals: only the 20m-1B has one
        assert args[0] == "cp" and "/runs/chess_big_bos/nocot_eval/" in args[1]
        if f"/{run_name('20m', 1e9, 8e-3, 0)}/" not in args[1]:
            raise subprocess.CalledProcessError(1, "aws")
        with open(args[2], "w") as f:
            json.dump(nocot, f)

    monkeypatch.setattr(hf_upload, "aws", aws)
    monkeypatch.setattr(subprocess, "run", None)  # nothing to export
    hf_upload.stage(argparse.Namespace(report=page, out=str(out), owner="someone"))
    card = lambda repo: (out / repo / "README.md").read_text()
    assert len(hf_upload.models()) == 25 and all((out / m[0] / "README.md").exists() for m in hf_upload.models())

    c = card("chess-20m-1b-pretrain")
    assert "# Chess 20M pretrained on 1B tokens" in c and "for 1B tokens (3,906 steps), at the peak learning rate its sweep picked (0.008)" in c
    assert "| 0.002 | – |\n| 0.004 | 0.6000 |\n| 0.008 **(picked)** | 0.5432 |\n| 0.016 | – |" in c  # the size's sweep
    assert "- **Final validation loss** (held-out games, per token): 0.5432." in c
    assert "| greedy | 12.3 | 12.3 | 12.3 | 12.3 | 12.3 | 12.3 |" in c and "| pass@16 | 45.6 |" in c
    assert "see [`someone/chess-20m-1b-sft`](https://huggingface.co/someone/chess-20m-1b-sft)" in c
    c = card("chess-20m-5b-pretrain")
    assert "for 5B tokens (19,531 steps)" in c and "per token): 0.4987." in c and "Without chain of thought" not in c
    c = card("chess-410m-10b-pretrain")  # no run files: the plan's steps and rate, no loss; no SFT of the 10B model
    assert "for 10B tokens (39,062 steps), at the peak learning rate its sweep picked (0.002)" in c
    assert "per token): –." in c and "After SFT" not in c

    c = card("chess-20m-1b-sft")
    assert "# Chess 20M (1B pretraining tokens) + SFT on search traces" in c and "[`someone/chess-20m-1b-pretrain`]" in c
    assert "final checkpoint (step 1,875)" in c and "peak lr 0.008 (the pretraining lr)" in c
    assert "| pass@1 | 80.0 | 70.0 | 60.0 | 50.0 | 40.0 | 50.0 |\n| pass@16 | 95.0 | 90.0 | 85.0 | 80.0 | 75.0 | 87.5 |" in c
    assert "the 81 game tokens plus the 4 reasoning tokens added for SFT" in c


def test_cot410_results(tmp_path, monkeypatch, capsys):
    synced = []
    monkeypatch.setattr(cot410_results, "aws", synced.append)
    score = lambda p1, p16: {"all": {"pass@1": p1, "pass@16": p16},
                             "groups": {b: {"pass@1": p1 - i / 10, "pass@16": p16} for i, b in enumerate(BANDS)}}
    name = "50m_1B_lr0.004_s0_sftlr0.004"
    new, old = tmp_path / "chess_cot410_noinj" / "sft_eval" / name, tmp_path / "chess_big_bos" / "sft16_eval" / name
    new.mkdir(parents=True)
    old.mkdir(parents=True)
    for step, p1 in ((0, 0.99), (250, 0.5), (500, 0.625), (1875, 0.6)):  # step 0 (before SFT) does not count
        (new / f"step{step}.json").write_text(json.dumps(score(p1, 0.9)))
    (new / "DONE").touch()
    (old / "step896.json").write_text(json.dumps(score(0.4, 0.8)))
    cot410_results.main(["--cache", str(tmp_path)])
    assert [c[-2:] for c in synced] == [[f"{cot410_results.S3}/runs/{d}", f"{tmp_path}/{d}"] for d in cot410_results.EVALS.values()]
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 + 8 * 3 and lines[0].split() == ["model", "variant", "steps", "best", "p@1", "p@16", *BANDS, "last", "p@1"]
    assert lines[1].split() == ["50m_1B", "old", "1", "ckpt", "last", "896", "896", "40.0", "80.0", "40", "30", "20", "10", "0", "40.0"]
    assert lines[2].split() == ["50m_1B", "inj", "(none", "yet)"]
    assert lines[3].split() == ["50m_1B", "noinj", "3", "ckpt", "last", "1875*", "500", "62.5", "90.0", "62", "52", "42", "32", "22", "60.0"]
    rows = json.load(open(tmp_path / "summary.json"))
    assert [(r["run"], r["variant"], r["best"], r["last"], r["done"]) for r in rows] == [
        ("50m_1B_lr0.004_s0", "old", 896, 896, False), ("50m_1B_lr0.004_s0", "noinj", 500, 1875, True)]
    assert rows[1]["curve"] == {"250": 0.5, "500": 0.625, "1875": 0.6} and rows[1]["all"] == {"pass@1": 0.625, "pass@16": 0.9}


def test_upload_with_a_fake_hub(tmp_path, monkeypatch):
    """upload makes the collection and one repo per model, private unless --public, and sends each staged dir; with a
    model not staged it stops before anything is created on the hub."""
    calls = []
    hub = types.SimpleNamespace(
        create_collection=lambda title, **kw: (calls.append(("collection", kw["namespace"], kw["private"])), types.SimpleNamespace(slug="someone/chess-1"))[1],
        create_repo=lambda rid, private, exist_ok: calls.append(("repo", rid, private)),
        upload_folder=lambda repo_id, folder_path, commit_message: calls.append(("upload", repo_id, folder_path)),
        add_collection_item=lambda slug, rid, kind, exists_ok: calls.append(("item", slug, rid)))
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: hub)
    repos = [m[0] for m in hf_upload.models()]
    for repo in repos[1:]:
        (tmp_path / repo).mkdir()
        (tmp_path / repo / "README.md").write_text("card")
    a = argparse.Namespace(out=str(tmp_path), owner="someone", public=False)
    with pytest.raises(SystemExit, match=f"^not staged in {tmp_path}: {repos[0]}$"):
        hf_upload.upload(a)
    assert calls == []
    (tmp_path / repos[0]).mkdir()
    (tmp_path / repos[0] / "README.md").write_text("card")
    hf_upload.upload(a)
    assert calls[0] == ("collection", "someone", True) and len(repos) == 25
    assert calls[1:] == [x for repo in repos for x in (("repo", f"someone/{repo}", True), ("upload", f"someone/{repo}", str(tmp_path / repo)),
                                                       ("item", "someone/chess-1", f"someone/{repo}"))]
