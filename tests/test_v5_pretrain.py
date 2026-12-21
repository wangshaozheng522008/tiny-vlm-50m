import json
import sqlite3

import numpy as np
import pytest

from minillm.corpus_utils import CorpusError, file_info, identity
from minillm.v5_expansion import clean, duplicate
from minillm.v5_pretrain import CONFIG, batch, check_progress, rate, windows
from minillm.v5_pretrain_release import approve, quotas, dataset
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


def test_short_chat_not_tutorial():
    from minillm.v5_expansion import category, dialogue

    text = dialogue(
        [
            {"role": "user", "content": "车站在哪里？"},
            {"role": "assistant", "content": "就在图书馆对面。"},
        ]
    )
    assert clean(text, str, chat=True)[0]
    assert not clean(text, str)[0]
    assert (
        category(
            "candidate-zh-wikipedia",
            "金融超市",
            "金融超市为家庭提供日常存款、支付、购物、消费等服务。",
        )
        == "encyclopedia"
    )
    assert (
        category(
            "candidate-zh-wikibooks",
            "软件教程",
            "问:怎么操作?\n答:先启动软件。\n问:怎么保存?\n答:点击保存。",
        )
        != "dialogue"
    )
    assert clean(text + "联系电话13800138000。", str, chat=True)[1] == "risk"


@pytest.mark.parametrize(
    "event,line", [("after_record", 1), ("after_record", 2), ("before_commit", 3)]
)
def test_crash_never_exposes_cursor(tmp_path, event, line):
    from minillm.v5_expansion import database, commit_batch, cursor

    db = database(tmp_path)
    values = ["红色的苹果与星星", "我去公园看了花展", "红色的苹果与星星"]

    def process(db, pos, text, counts):
        reason = duplicate(db, pos, text)
        if not reason:
            db.execute(
                "insert into pool values(?,?,?,?,?,?,?)",
                (str(pos), "demo", "general", text, 8, "x", identity(text)),
            )
        counts[reason or "kept"] += 1

    def crash(when, where):
        if (when, where) == (event, line):
            raise RuntimeError

    with pytest.raises(RuntimeError):
        commit_batch(db, "demo", {}, 0, values, process, crash)
    db.close()
    db = database(tmp_path)
    assert cursor(db, "demo", {})[0] == 0
    assert all(
        db.execute("select count(*) from " + t).fetchone()[0] == 0
        for t in ("docs", "bands", "pool")
    )
    assert commit_batch(db, "demo", {}, 0, values, process) == (
        3,
        {"kept": 2, "new_exact": 1},
    )
    with pytest.raises(ValueError, match="stale"):
        commit_batch(db, "demo", {}, 0, values, process)


@pytest.mark.parametrize("fmt", ["json", "txt", "jsonl", "parquet"])
def test_compressed_import(tmp_path, fmt):
    import gzip
    from minillm.v5_expansion import stream

    rows = [dict(text="阳光灿烂"), dict(text="秋日和风")]
    p = tmp_path / ("input." + fmt + ".gz")
    if fmt == "parquet":
        pa = pytest.importorskip("pyarrow")
        import pyarrow.parquet as pq

        pq.write_table(pa.Table.from_pylist(rows), tmp_path / "data")
        raw = (tmp_path / "data").read_bytes()
    elif fmt == "json":
        pytest.importorskip("ijson")
        raw = json.dumps(rows).encode()
    elif fmt == "jsonl":
        raw = "\n".join(map(json.dumps, rows)).encode()
    else:
        raw = "\n\n".join(r["text"] for r in rows).encode()
    p.write_bytes(gzip.compress(raw))
    assert list(stream(p, fmt)) == rows


def test_stratified_review_rejects_tamper(tmp_path, monkeypatch):
    from minillm import v5_auto_review as review
    from minillm.v5_expansion import database

    db = database(tmp_path)
    for i in range(220):
        text = "下雨了，大家撑起了雨伞。" + str(i)
        db.execute(
            "insert into pool values(?,?,?,?,?,?,?)",
            (str(i), "demo", "general", text, 100 + i, "demo", identity(text)),
        )
    monkeypatch.setattr(review, "complete", lambda *a: dict(content="A"))
    trials, ids = review.assess_group(db, "demo", "general", 0, tmp_path / "audit")
    assert len(trials[0]["samples"]) == 200 and len(ids) == 220
    next((tmp_path / "audit").glob("*.json")).write_text(
        '{"raw":{"content":"C"},"binding":{}}'
    )
    with pytest.raises(ValueError, match="evidence"):
        review.assess_group(db, "demo", "general", 0, tmp_path / "audit", True)


def test_end_to_end_after_stage_before_commit(
    tmp_path, monkeypatch, nano_cfg, tiny_tokenizer
):
    import torch
    from minillm.model import MiniLLM
    from minillm import (
        v5_pretrain as train,
        v5_pretrain_campaign as campaign,
        v5_pretrain_release as release,
    )
    from minillm.v5_expansion import database, stream
    from minillm.v5_sft_evaluation import quantized_best
    from minillm.train import load_model_checkpoint, save_model_checkpoint
    from minillm.v5_auto_review import assess_group
    from minillm import v5_auto_review

    cpu = torch.device("cpu")
    monkeypatch.setattr(train, "DEVICE", cpu)
    monkeypatch.setattr(campaign, "DEVICE", cpu)
    monkeypatch.setattr(v5_auto_review, "complete", lambda *a: dict(content="A"))
    monkeypatch.setattr(release, "TARGET", {"general": 400})
    tok = tiny_tokenizer
    db = database(tmp_path)
    source = tmp_path / "fixture.jsonl"
    text = "春天来了，院子里的花开了，孩子们一起去公园散步。清晨微风拂过水面，天空逐渐明亮起来。街角卖菜的人开始整理新鲜的蔬菜，远处传来清脆的自行车铃声。小林带着一把雨伞，走到公交站旁等车。今天他要去图书馆，借一本讲述自然风光的书。"
    source.write_text(
        "\n".join(json.dumps(dict(text=text + str(i) + "。")) for i in range(10))
    )
    for i, r in enumerate(stream(source, "jsonl")):
        t = clean(r["text"], str)[0]
        n = len(tok.encode_document(t, category="zh"))
        db.execute(
            "insert into pool values(?,?,?,?,?,?,?)",
            (str(i), "demo", "general", t, n, "demo", identity(t)),
        )
    trials, ids = assess_group(db, "demo", "general", 0, tmp_path / "audit")
    assert len(ids) == 10
    selection = release.allocate(
        [(k, "general", n, False) for k in ids],
        {s: quotas(s) for s in ("test", "val", "train")},
        dict(train=0, val=0, test=0),
    )
    root = tmp_path / "frozen"
    root.mkdir()
    stats = release.pack(root, db, selection, tok)
    assert stats["train"]["supervised"] == {"general": 400}
    assert sum(len(v) for v in selection.values()) == len(
        {r["id"] for v in selection.values() for r in v}
    )
    # Exercise the packing and reader contract independently of production model provenance.
    monkeypatch.setattr(release, "approve", lambda *args: None)
    manifest = dict(
        inventory={},
        review=trials,
        files={p.name: file_info(p) for p in root.iterdir()},
        tokenizer=tok.fingerprint,
    )
    train.publish(
        root / "manifest.json", dict(content_id=identity(manifest), **manifest)
    )
    cfg = dict(
        json.loads(CONFIG.read_text()),
        max_seq_len=24,
        grad_accum=2,
        save_every=2,
        stage_tokens=200,
    )

    def read(split):
        return dataset(root, split, cfg, dict(tokenizer=tok.fingerprint))

    cid, data, plan, _ = read("train")
    base = tmp_path / "base.pt"
    save_model_checkpoint(
        base,
        MiniLLM(nano_cfg),
        tok,
        step=0,
        tokens=0,
        val_loss=None,
        extra=dict(mode="pretrain"),
    )
    monkeypatch.setattr(
        train, "load_base", lambda path: load_model_checkpoint(path, cpu)[0]
    )
    stage = campaign.stage_writer(tmp_path, read("val"), tok, base)

    def interrupt(i, *args):
        stage(i, *args)
        if i == 1:
            raise RuntimeError("simulated outage")

    def run(fn):
        train.train(
            cfg,
            base,
            data,
            plan,
            tmp_path,
            dict(content_id=cid),
            diagnostic=False,
            stage=fn,
        )

    with pytest.raises(RuntimeError, match="simulated outage"):
        run(interrupt)
    retained = file_info(tmp_path / "stage-1/state.pt")
    run(stage)
    run(stage)
    assert retained == file_info(tmp_path / "stage-1/state.pt")
    assert json.loads((tmp_path / "complete.json").read_text())["tokens"] == 400
    best = min(
        tmp_path.glob("stage-*"),
        key=lambda p: json.loads((p / "validation.json").read_text())["losses"]["all"][
            "loss"
        ],
    )
    decision = dict(content_id=cid, best=best.name)
    train.publish(tmp_path / "selection.json", decision)
    quant = quantized_best(best / "model.pt", tok, tmp_path / "int4")
    args = (
        tmp_path,
        root,
        tok,
        decision,
        read("test"),
        {"best": best / "model.pt", "int4": quant},
    )
    campaign.locked_tests(*args)
    campaign.locked_tests(*args)
    (tmp_path / "test-int4/windows.jsonl").write_text("")
    with pytest.raises(CorpusError):
        campaign.locked_tests(*args)


def test_grade_replay_requires_raw_evidence(tmp_path, monkeypatch):
    from minillm import v5_pretrain_score as grading

    row = dict(
        prompt=[{"role": "user", "content": "下雨了怎么办？"}],
        reference="带伞",
        text="带伞。",
    )
    weight = {"sha256": "fixture"}
    monkeypatch.setattr(
        grading, "complete", lambda *args: {"content": "111111\n答复切题。"}
    )
    with pytest.raises(FileNotFoundError):
        grading.judge(row, weight, tmp_path, replay=True)
    grades, proof = grading.judge(row, weight, tmp_path)
    assert grades["relevance"] == "1"
    assert grades["context_understanding"] == "X"

    def unexpected_model_call(*args):
        pytest.fail("replay called the model")

    monkeypatch.setattr(grading, "complete", unexpected_model_call)
    assert grading.judge(row, weight, tmp_path, replay=True) == (grades, proof)
    grade_file = next(tmp_path.glob("*.json"))
    payload = json.loads(grade_file.read_text())
    payload["raw"]["content"] = "X11111\n无效评分。"
    grade_file.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="incomplete grade"):
        grading.judge(row, weight, tmp_path, replay=True)
