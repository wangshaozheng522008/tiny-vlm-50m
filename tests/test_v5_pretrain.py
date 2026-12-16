import json
import sqlite3

import numpy as np
import pytest

from minillm.corpus_utils import CorpusError, file_info, identity
from minillm.v5_expansion import clean, duplicate
from minillm.v5_pretrain import CONFIG, batch, check_progress, rate, windows
from minillm.v5_pretrain_release import approve, quotas, split_for, dataset
from minillm.v5_sft_provenance import verified_path


def test_short_tail_is_not_a_boundary_target():
    data = np.arange(15, dtype="<u2")
    plan = list(windows([6, 9], 4))
    assert plan == [(0, 4), (3, 3), (6, 4), (9, 4), (12, 3)]
    assert [y for w in plan for y in batch(data, w)["labels"][0, 1:].tolist()] == [
        *range(1, 6),
        *range(7, 15),
    ]


@pytest.mark.parametrize("field", ["lr", "tokens", "step", "cursor"])
def test_replay_detects_mismatch(field):
    cfg = json.loads(CONFIG.read_text())
    plan = [(i * 3, 4) for i in range(17)]
    history = [
        dict(step=i + 1, tokens=n * 3, cursor=n, lr=rate(cfg, i, 3))
        for i, n in enumerate((8, 16, 17))
    ]
    assert check_progress(history, plan, cfg) == 51
    assert history[-1]["lr"] == cfg["min_lr"]
    history[1][field] += 1
    with pytest.raises(ValueError):
        check_progress(history, plan, cfg)


def test_root_map_retains_digest(tmp_path, monkeypatch):
    p = tmp_path / "raw"
    p.write_text("original")
    ref = dict(path="/prior/raw", file=file_info(p))
    monkeypatch.setenv("MINILLM_ASSET_ROOTS", json.dumps({"/prior": str(tmp_path)}))
    assert verified_path(ref) == p
    p.write_text("changed")
    with pytest.raises(CorpusError):
        verified_path(ref)
    with pytest.raises(ValueError):
        verified_path(dict(ref, path="/prior/../escape"))


def test_duplicate_and_noise():
    db = sqlite3.connect(":memory:")
    db.executescript(
        "create table docs(id,digest,sig,origin);create table bands(band,id);"
    )
    text = "".join(chr(0x4E00 + i) for i in range(500))
    assert clean(text + "。", str)[0] == text + "。"
    assert clean(text + "\n" + text, str)[1] == "repeated_paragraph"
    assert clean(text + "加微信。", str)[1] == "noise"
    duplicate(db, "historical", text, True)
    assert duplicate(db, "a", text) == "history_exact"
    assert duplicate(db, "b", text + "例外") == "history_near"


def test_scope_and_quotas():
    assert [sum(quotas(s).values()) for s in ("train", "val", "test")] == [
        100000000,
        1000000,
        1000000,
    ]
    with pytest.raises(ValueError):
        approve(dict(decision="APPROVED", scope="v5-language-10m"), {})


def test_small_frozen_dataset(tmp_path, monkeypatch):
    from minillm import v5_pretrain_release as release

    monkeypatch.setattr(release, "TARGET", {"life": 6})
    review = dict(
        decision="APPROVED",
        scope="v5-language-pretrain-100m-v1",
        inventory_sha256=identity({}),
        reviewer="fixture",
        license_evidence="fixture",
        fluency="PASS",
        facts="PASS",
        context="PASS",
        category="PASS",
        historical_dedup="PASS",
    )
    key = next(str(i) for i in range(100) if split_for(str(i)) == "train")
    (tmp_path / "train.json").write_text(
        json.dumps([dict(id=key, tokens=7, original=9, category="life")])
    )
    np.arange(7, dtype="<u2").tofile(tmp_path / "train.bin")
    manifest = dict(
        files={p.name: file_info(p) for p in tmp_path.iterdir()},
        review=review,
        inventory={},
        tokenizer="fixture",
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(manifest, content_id=identity(manifest)))
    )
    args = (tmp_path, "train", dict(max_seq_len=4, seed=42), dict(tokenizer="fixture"))
    assert sorted(dataset(*args)[2]) == [(0, 4), (3, 4)]
    (tmp_path / "train.bin").write_bytes(b"bad")
    with pytest.raises(CorpusError):
        dataset(*args)
