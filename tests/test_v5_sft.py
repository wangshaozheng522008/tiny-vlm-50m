"""PR #22 regressions for mask boundaries, frozen probes, and interrupted epoch replay."""
import copy
import os
import signal

import pytest
import torch

from minillm import train as trainer
from minillm.checkpoint import load_training_state
from minillm.config import MINILLM_NANO
from minillm.corpus_utils import CorpusError
from minillm.model import MiniLLM
from minillm.quantization_provenance import verify_quantized_tensors
from minillm.quantize import quantize_model
from minillm.tokenizer import END_OF_TURN_ID
from minillm.train import TrainingOptions, fit
from minillm.training_milestones import require_identical_weights
from minillm.v5_sft_data import StrictChatDataset, check_overlap, historical_tasks, write_rows
from minillm.v5_sft_evaluation import knowledge_specs


def example(key, *turns):
    return {"id": key, "topic_category": "日常生活对话",
            "messages": [{"role": ("user", "assistant")[i % 2], "content": content}
                         for i, content in enumerate(turns)]}


def test_strict_sft_masks_prefix_and_stops(tiny_tokenizer):
    row = example("a", "哪里有阳光？", "窗边有阳光。", "我能在那里看书吗？", "可以在窗边看书。")
    data = StrictChatDataset("unused", tiny_tokenizer, 512, rows=[row])
    ids, labels = (data[0][key].tolist() for key in ("input_ids", "labels"))
    expected = [-100] * len(ids)
    for turn in (1, 3):
        prefix = tiny_tokenizer.apply_chat_template(row["messages"][:turn], add_generation_prompt=True)
        assert ids[:len(prefix)] == prefix
        end = ids.index(END_OF_TURN_ID, len(prefix))
        expected[len(prefix):end + 1] = ids[len(prefix):end + 1]
    assert labels == expected
    with pytest.raises(ValueError, match="truncation"):
        StrictChatDataset("unused", tiny_tokenizer, len(ids) - 1, rows=[row])


def test_historical_sources_and_near_overlap():
    tasks, world = historical_tasks()
    assert len(tasks) == 300
    assert len(list(knowledge_specs(world))) == 97
    history = [{"id": "history", "prompt": "秋天的早晨为什么容易见到露水？"}]
    almost = example("a", "在秋天的早晨为什么容易见到露水？", "早晨温度低。")
    assert check_overlap([almost], history) == [["historical:history", "a"]]


@pytest.mark.parametrize("location", ("codes", "scales", "fp16"))
def test_quantization_provenance_rejects_tensor_changes(location):
    model = MiniLLM(MINILLM_NANO)
    payload = quantize_model(model)
    verify_quantized_tensors(payload, model)
    corrupted = copy.deepcopy(payload)
    if location == "fp16":
        tensor = next(iter(corrupted["fp16"].values()))
    else:
        tensor = next(iter(corrupted["quantized"].values()))[location]
    flat = tensor.flatten()
    flat[0] = int(flat[0]) ^ 1 if location == "codes" else float(flat[0]) + 1
    with pytest.raises(ValueError, match="quantized source mismatch"):
        verify_quantized_tensors(corrupted, model)


@pytest.mark.parametrize("state_file", ("state.pt", "state.prev.pt"))
@pytest.mark.parametrize("device", ("cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))))
def test_strict_sft_epoch_tail_and_resume(tmp_path, tiny_tokenizer, monkeypatch, state_file, device):
    rows = [example("a", "天空是什么颜色？", "天空是蓝色的。"),
            example("b", "窗户要关吗？", "下雨了，先关窗吧。"),
            example("c", "春天到了吗？", "院子里的花开了。")]
    path = tmp_path / "data.jsonl"
    write_rows(path, rows)
    dataset = StrictChatDataset(path, tiny_tokenizer, 128)
    cfg = MINILLM_NANO.copy()
    cfg.vocab_size = tiny_tokenizer.vocab_size
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(42)
    initial = MiniLLM(cfg)

    def run(name, resume=None):
        out = tmp_path / name
        model = copy.deepcopy(initial)
        opts = TrainingOptions(out=str(out), epochs=2, batch_size=1, grad_accum=2,
                               save_every=1, val_every=2, log_every=1, device=device,
                               precision="fp32", threads=1, grad_checkpointing=True,
                               milestone_steps=(0, 2, 4), validate_before_milestone=True, cosine_final_update=True,
                               provenance={"test": "sft full replay"},
                               resume=str(out / resume) if resume else None)
        return fit(opts, model, tiny_tokenizer, dataset, dataset, mode="sft")

    run("continuous")
    original = trainer._train_step
    count = 0
    def stop_at_epoch(*args, **kwargs):
        nonlocal count
        result = original(*args, **kwargs)
        count += 1
        if count == 2:
            os.kill(os.getpid(), signal.SIGTERM)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "_train_step", stop_at_epoch)
        assert run("resumed")["stop_reason"] == "SIGTERM"
    assert run("resumed", state_file)["stop_reason"] == "target_reached"
    uninterrupted = load_training_state(tmp_path / "continuous/state.pt")
    resumed = load_training_state(tmp_path / "resumed/state.pt")
    assert resumed["samples_seen"] == 6
    assert resumed["tokens_seen"] == 2 * dataset.stats["supervised_tokens"]
    assert resumed["history"] == uninterrupted["history"]
    require_identical_weights(uninterrupted["model"], resumed["model"], "SFT recovery")
    assert resumed["optimizer"]["param_groups"] == uninterrupted["optimizer"]["param_groups"]
    assert resumed["optimizer"]["param_groups"][0]["lr"] == resumed["manifest"]["training"]["min_learning_rate"]
    for key, slot in resumed["optimizer"]["state"].items():
        require_identical_weights(uninterrupted["optimizer"]["state"][key], slot, "SFT AdamW recovery")
    assert resumed["rng"]["python"] == uninterrupted["rng"]["python"]
    assert torch.equal(resumed["rng"]["torch"], uninterrupted["rng"]["torch"])
    if device == "cuda":
        for actual, expected in zip(resumed["rng"]["cuda"], uninterrupted["rng"]["cuda"], strict=True):
            assert torch.equal(actual, expected)
        from minillm.quantize import save_quantized

        source = copy.deepcopy(initial)
        source.load_state_dict(resumed["model"])
        quantized = tmp_path / "resumed-int4.pt"
        save_quantized(quantized, source, 4, 128, tokenizer_fingerprint=tiny_tokenizer.fingerprint)
        payload = torch.load(quantized, map_location="cpu", weights_only=True)
        comparison = copy.deepcopy(initial)
        comparison.load_state_dict(uninterrupted["model"])
        verify_quantized_tensors(payload, comparison)
    assert torch.equal(resumed["rng"]["torch"], uninterrupted["rng"]["torch"])


@pytest.fixture
def original_batch(tmp_path):
    from minillm.corpus_utils import identity
    from minillm.training_manifest import write_json
    from minillm.v5_sft_provenance import reference, replay_batch

    receipt = tmp_path / "receipt.json"
    raw = tmp_path / "raw.jsonl"
    manifest = tmp_path / "batch.json"
    write_json(receipt, {"model": "local-teacher", "scope": "training_allowed", "source": "test source",
                         "evidence": "fixture license", "historical_answers_visible": False,
                         "prompt": "fixture prompt", "parameters": {"seed": 42}, "usage": {"calls": 0},
                         "api_calls": 0, "allowed_splits": ["train"]})
    rows = [dict(example(f"row{i}", f"测试问题第{i}条怎么写？", "这是测试答案。"),
                 topic="测试", fact_family="事实", question_family="问题", dialogue_family="对话")
            for i in range(50)]
    write_rows(raw, rows)
    write_json(manifest, {"schema_version": 2, "mode": "offline", "batch": {"id": "fixture", "split": "train"},
                          "model": "local-teacher", "authorization": reference(receipt),
                          "originals": [reference(raw)]})
    _, candidates = replay_batch(manifest)
    assert candidates[0]["message_sha256"] == identity(rows[0]["messages"])
    return receipt, manifest, candidates


@pytest.mark.parametrize("change", ("split", "message", "model", "scope", "batch", "allowed"))
def test_freeze_rejects_rehashed_candidate_change(tmp_path, original_batch, change):
    from minillm.corpus_utils import identity
    from minillm.v5_sft_data import freeze

    receipt, manifest, candidates = original_batch
    row = candidates[0]
    if change == "split":
        row["split"] = "val"
    elif change == "message":
        row["messages"][1]["content"] = "替换后的答案。"
    elif change == "model":
        row["generation"]["model"] = "different-model"
    elif change == "scope":
        row["generation"]["scope"] = "evaluation_only"
    elif change == "batch":
        row["generation"]["batch"] = "absent"
    else:
        row["generation"]["allowed_splits"] = ["train", "val", "test"]
    row["message_sha256"] = identity(row["messages"])
    source = tmp_path / "candidates.jsonl"
    write_rows(source, candidates)
    with pytest.raises(ValueError, match="differs from original batch"):
        freeze(source, tmp_path / "reviews.jsonl", tmp_path / "frozen", None, 512,
               inspected={}, batch_manifests=[manifest], review_evidence=[receipt])


@pytest.mark.parametrize("scope, exposed", (("evaluation_only", False), ("training_allowed", True)))
def test_original_authorization_cannot_admit_training(original_batch, scope, exposed):
    from minillm.assessment_io import read_json
    from minillm.training_manifest import write_json
    from minillm.v5_sft_provenance import reference, replay_batch

    receipt, manifest, _ = original_batch
    auth = read_json(receipt)
    auth.update(scope=scope, historical_answers_visible=exposed)
    del auth["allowed_splits"]
    write_json(receipt, auth)
    batch = read_json(manifest)
    batch["authorization"] = reference(receipt)
    write_json(manifest, batch)
    with pytest.raises(ValueError, match="batch split outside authorization"):
        replay_batch(manifest)


def test_historical_cloze_is_visible_to_prefreeze_screen():
    from minillm.v5_sft_data import historical_admission_tasks

    history = historical_admission_tasks()
    probe = next(row for row in history if row["id"].endswith("-cloze"))
    train = example("polluted", probe["prompt"], probe["reference"])
    assert [f"historical:{probe['id']}", "polluted"] in check_overlap([train], history)
    complete = example("also-polluted", probe["prompt"] + probe["reference"], "对。")
    assert [f"historical:{probe['id']}:completed", "also-polluted"] in check_overlap([complete], history)
    shared_answer = example("shared-answer", "你刚才记住的词是什么？", probe["reference"])
    assert not check_overlap([shared_answer], history)


def test_test_unlock_requires_lock_and_selected_checkpoint(tmp_path):
    from minillm.v5_sft_evaluation import TEST_NODES, test_receipt as access_test

    lock = tmp_path / "lock.json"
    binding = {"test_nodes": list(TEST_NODES), "inputs": {}}
    with pytest.raises(ValueError, match="immutable Validation"):
        access_test(lock, binding, "base20m", tmp_path / "test")
    with pytest.raises(ValueError, match="only Base"):
        access_test(lock, binding, "epoch2", tmp_path / "test")


@pytest.mark.parametrize("changed", ("model", "dataset", "generalization", "protocol", "cached"))
def test_test_cache_revalidates_inputs_and_predictions(tmp_path, changed):
    from minillm.assessment_io import publish_manifest
    from minillm.training_manifest import write_json
    from minillm.v5_sft_evaluation import TEST_NODES, test_receipt as access_test
    from minillm.v5_sft_provenance import reference

    lock, cache = tmp_path / "lock.json", tmp_path / "test"
    names = ("model", "dataset", "generalization", "protocol")
    for name in names:
        (tmp_path / name).write_text("original")
    expected = {"test_nodes": list(TEST_NODES), "inputs": {n: reference(tmp_path / n) for n in names}}
    write_json(lock, expected)
    binding = access_test(lock, expected, "best_fp32", cache)
    cache.mkdir()
    for name in ("result.json", "chat-test.jsonl", "chat-test-generated.jsonl"):
        (cache / name).write_text("fixture report")
    publish_manifest(cache, "manifest.json", {"binding": binding})
    assert access_test(lock, expected, "best_fp32", cache) == binding
    (cache / "chat-test.jsonl" if changed == "cached" else tmp_path / changed).write_text("tampered")
    with pytest.raises(CorpusError, match="SHA256"):
        access_test(lock, expected, "best_fp32", cache)


@pytest.mark.parametrize("failure", ("loss", "matches", "ends", "roles", "nonfinite", "result"))
def test_diagnostic_recomputes_gate_from_raw_generations(tiny_tokenizer, tmp_path, failure):
    from minillm.assessment_io import publish_manifest
    from minillm.tokenizer import USER_ID
    from minillm.training_manifest import write_json
    from minillm.v5_sft_evaluation import verify_diagnostic

    tokenizer = tiny_tokenizer
    answer = tokenizer.decode(tokenizer.encode("你好"))
    picked = [example(str(i), "你好吗？", answer) for i in range(32)]
    predictions = []
    for i, row in enumerate(picked):
        ids = tokenizer.encode(answer)
        if failure == "matches" and i < 4:
            ids = []
        if failure == "roles" and i == 0:
            ids = [USER_ID, *ids]
        text = tokenizer.decode(ids)
        if failure != "ends" or i >= 4:
            ids.append(END_OF_TURN_ID)
        predictions.append({"id": row["id"], "prompt": row["messages"][:1], "reference": answer,
                            "strategy": "greedy", "seed": 42, "turn": 1, "text": text, "generated_ids": ids,
                            "exact_surface_match": True, "end_of_turn": True, "role_confusion": False})
    write_rows(tmp_path / "predictions.jsonl", predictions)
    write_json(tmp_path / "result.json", {"status": "PASS"})
    binding = {"fixture": True}
    publish_manifest(tmp_path, "manifest.json", {"binding": binding})
    curve = [{"loss": .10001 if failure == "loss" else .1}]
    with pytest.raises(ValueError, match="formal diagnostic failed"):
        verify_diagnostic(tmp_path, picked, tokenizer, binding, curve, int(failure == "nonfinite"))


def test_incomplete_generalization_cannot_be_frozen(tmp_path):
    from minillm.v5_sft_evaluation import generalization_rows

    with pytest.raises(ValueError, match="required"):
        generalization_rows(None, [], [], [])
    source = tmp_path / "incomplete.jsonl"
    source.touch()
    with pytest.raises(ValueError, match="incomplete"):
        generalization_rows(source, [], [], [])


def test_prefreeze_rejects_reviewed_historical_cloze(monkeypatch):
    from minillm import v5_sft_data as corpus
    from minillm.corpus_utils import identity

    probe = next(row for row in corpus.historical_admission_tasks() if row["id"].endswith("-cloze"))
    contaminated = example("cloze", probe["prompt"], probe["reference"])
    clean = [example("v", "试验记录里刚写了哪一句？", "写的是小鱼在水里。"),
             example("t", "我来把纸条夹在本子里吧？", "好，请放在第一页。")]
    category = contaminated["topic_category"]
    monkeypatch.setattr(corpus, "QUOTAS", {split: {category: 10} for split in ("train", "val", "test")})
    # Raise the contamination error ahead of the unrelated test-only quota fixture.
    rows = [contaminated, *clean]
    for row, split in zip(rows, ("train", "val", "test"), strict=True):
        row.update(split=split, message_sha256=identity(row["messages"]), generation={"model": "source"})
    selected = {row["id"]: row for row in rows}
    decisions = [{"id": row["id"], "message_sha256": row["message_sha256"], "status": "PASS",
                  "reviewer": "independent", "origin": "human", "evidence": {"reason": "fixture"},
                  **{key: row["id"] for key in corpus.FAMILIES},
                  "checks": {key: "PASS" for key in corpus.CHECKS}} for row in rows]
    with pytest.raises(ValueError, match="historical"):
        corpus.reviewed_splits(selected, decisions, {})


def test_generalization_requires_original_independent_review(tmp_path):
    from minillm.training_manifest import write_json
    from minillm.v5_sft_data import verify_review_evidence
    from minillm.v5_sft_provenance import reference

    artifact = tmp_path / "review.json"
    write_json(artifact, {"reviewer": "fixture-reviewer",
                          "rows": [{"id": "g1", "accept": True, "reason": "checked the fixture",
                                    "message_sha256": "fixture-hash"}]})
    review = {"id": "g1", "reviewer": "fixture-reviewer", "message_sha256": "fixture-hash", "evidence": {"artifact": str(artifact), "reason": "checked the fixture"}}
    verify_review_evidence([review], [reference(artifact)])
    review["evidence"]["artifact"] = str(tmp_path / "unrelated.json")
    with pytest.raises(ValueError, match="missing linked reviewer artifact"):
        verify_review_evidence([review], [reference(artifact)])


def test_generalization_freeze_binds_anchor_and_review(tmp_path, monkeypatch):
    from minillm import v5_sft_evaluation as evaluation
    from minillm.corpus_utils import identity
    from minillm.training_manifest import write_json
    from minillm.v5_sft_data import CHECKS

    kinds = tuple(evaluation.GENERALIZATION_QUOTAS)
    monkeypatch.setattr(evaluation, "GENERALIZATION_QUOTAS", dict.fromkeys(kinds, 1))
    monkeypatch.setattr(evaluation, "historical_admission_tasks", lambda: [])
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    anchors = [
        dict(example("fact", "海风会带来什么气味？", "有时会闻到海水和海藻的气味。"),
             fact_family="海风气味", question_family="问气味"),
        dict(example("expression", "写一句便条告诉姐姐水壶放在窗下。", "姐姐，水壶放在窗下。"),
             fact_family="水壶位置", question_family="通知物品位置"),
    ]
    write_rows(dataset / "train.jsonl", anchors)
    for split in ("val", "test"):
        write_rows(dataset / f"{split}.jsonl", [])
    receipt = tmp_path / "review.json"
    reviewer = "independent fixture reviewer"
    cases = [
        dict(example("g-fact", "在海边闻到一股咸腥味，可能从哪儿来？", "可能是海水和海藻的气味随风吹过来。"),
             fact_family="海风气味", question_family="海边咸腥味来源"),
        dict(example("g-expression", "用短信跟室友说雨伞在玄关左边。", "雨伞在玄关左边。"),
             fact_family="雨伞位置", question_family="通知物品位置"),
        dict(example("g-unseen", "印刷时活字可以重新排列吗？", "可以，活字用过之后还能拆开重新排列。"),
             fact_family="活字重排", question_family="印刷排字"),
    ]
    for row, anchor, kind in zip(cases, (*anchors, None), kinds, strict=True):
        row.update(topic_category=kind, source={"model": "fixture generator", "evidence": "fixture"})
        if anchor:
            row.update(anchor_id=anchor["id"], anchor_message_sha256=identity(anchor["messages"]))
        row["review"] = {"reviewer": reviewer, "origin": "independent_model",
                         "message_sha256": identity(row["messages"]),
                         "evidence": {"artifact": str(receipt), "reason": "fixture decision"},
                         "checks": dict.fromkeys((*CHECKS, "family_membership", "anchor_relationship"), "PASS")}
    write_json(receipt, {"reviewer": reviewer, "rows": [
        {"id": row["id"], "accept": True, "reason": "fixture decision",
         "message_sha256": identity(row["messages"])} for row in cases]})
    source, target = tmp_path / "general.jsonl", tmp_path / "generalization"
    write_rows(source, cases)
    frozen = {"content_id": "frozen-fixture"}
    evaluation.freeze_generalization(source, target, dataset, frozen, [receipt])
    assert evaluation.frozen_generalization(target, dataset, frozen) == cases
    with pytest.raises(ValueError, match="corpus identity differs"):
        evaluation.frozen_generalization(target, dataset, {"content_id": "another-corpus"})
    cases[0]["anchor_message_sha256"] = "different-anchor"
    changed = tmp_path / "wrong-anchor.jsonl"
    write_rows(changed, cases)
    with pytest.raises(ValueError, match="anchor message hash"):
        evaluation.generalization_rows(changed, anchors, [], [])
    receipt.write_text("{}")
    with pytest.raises(CorpusError, match="SHA256"):
        evaluation.frozen_generalization(target, dataset, frozen)


@pytest.mark.parametrize("grounding_issue", ("none", "role", "uncited", None))
def test_candidate_review_verifies_grounding_of_tentative_pass(tmp_path, monkeypatch, grounding_issue):
    import json
    from pathlib import Path

    from minillm.corpus_utils import identity
    from minillm.v5_sft_data import FAMILIES

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_v5_sft_local as audit

    row = example("candidate", "你能帮忙挪一下椅子吗？", "可以，我帮你挪。")
    row["message_sha256"] = identity(row["messages"])
    calls = []

    def inference(port, system, prompt, schema, **parameters):
        del port, schema, parameters
        calls.append(system)
        payload = json.loads(prompt)[0]
        if system == audit.REVIEW_SYSTEM:
            assert payload["dialogue"] == [m["content"] for m in row["messages"]]
            decision = {"id": 1, "reason": "内容审核通过", "issue": "none", **dict.fromkeys(FAMILIES, "测试族")}
        elif grounding_issue is None:
            return {"model": "fixture-reviewer", "content": '{"rows":[]}'}
        else:
            assert payload["turns"] == [{"用户原句": row["messages"][0]["content"],
                                         "助手原句": row["messages"][1]["content"]}]
            quote = "与原文无关" if grounding_issue == "uncited" else "我帮你挪"
            issue = "role" if grounding_issue == "uncited" else grounding_issue
            decision = {"id": 1, "reason": "依据复核结果", "issue": issue, "answer_quote": quote}
        return {"model": "fixture-reviewer", "content": json.dumps({"rows": [decision]})}

    monkeypatch.setattr(audit, "inference", inference)
    decisions = audit.audit_group(tmp_path, 0, [row], 0, "fixture-reviewer")
    assert calls[0] == audit.REVIEW_SYSTEM and calls[1:] == [audit.GROUNDING_SYSTEM] * (len(calls) - 1)
    if grounding_issue in (None, "uncited"):
        assert decisions == []
    else:
        assert len(decisions) == 1
        assert decisions[0]["grounding"]["issue"] == grounding_issue
        assert decisions[0]["accept"] is (grounding_issue == "none")
        assert decisions[0]["message_sha256"] == row["message_sha256"]
    assert audit.audit_group(tmp_path, 0, [row], 0, "fixture-reviewer") == decisions


def test_supplement_targets_quota_cells_without_modifying_previous_round(tmp_path, monkeypatch):
    from pathlib import Path

    from minillm.assessment_io import read_json
    from minillm.training_manifest import write_json
    from minillm.v5_sft_provenance import reference

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_v5_sft_local import plan_supplement

    source = tmp_path / "selection-status.json"
    cell = "日常生活对话|single"
    status = {"unfilled": {"train": {}, "val": {}, "test": {cell: 55}},
              "strata": {"test": {cell: {"selected": 100, "candidates": 255}}}}
    write_json(source, status)
    plan_supplement(tmp_path, 1)
    plan_file = tmp_path / "supplement-001" / "plan.json"
    plan = read_json(plan_file)
    assert plan["selection"] == reference(source)
    assert len({b["id"] for b in plan["batches"]}) == len(plan["batches"])
    assert sum(batch["count"] for batch in plan["batches"]) > 55
    assert all(batch["split"] == "test" and batch["topic_category"] == "日常生活对话"
               and not batch["multiturn"] and batch["count"] % 5 == 0 for batch in plan["batches"])
    plan_supplement(tmp_path, 1)
    assert read_json(plan_file) == plan
    status["unfilled"]["test"][cell] += 1
    write_json(source, status)
    with pytest.raises(ValueError, match="bound to another quota report"):
        plan_supplement(tmp_path, 1)


def test_combined_collection_reuses_evidence_and_rejects_duplicate_ids(tmp_path, monkeypatch):
    from pathlib import Path

    from minillm.assessment_io import read_json, records
    from minillm.corpus_utils import file_info
    from minillm.training_manifest import write_json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_v5_sft_local import combined_collection

    def write_collection(directory, key, tokens):
        directory = directory / "collected"
        directory.mkdir(parents=True)
        path = directory / "candidates.jsonl"
        write_rows(path, [{"id": key, "split": "test"}])
        write_json(directory / "manifest.json", {"candidates": file_info(path),
                                                 "new_usage": {"prompt_tokens": tokens}})

    initial, extra, output = (tmp_path / name for name in ("initial", "extra", "admission"))
    write_collection(initial, "candidate-1", 8)
    write_collection(extra, "candidate-2", 12)
    combined = combined_collection(output, [initial, extra])
    assert [r["id"] for r in records(combined)] == ["candidate-1", "candidate-2"]
    assert read_json(combined.with_name("manifest.json"))["new_usage"] == {"prompt_tokens": 20}
    assert combined_collection(output, [initial, extra]) == combined

    duplicate = tmp_path / "duplicate"
    write_collection(duplicate, "candidate-1", 3)
    with pytest.raises(ValueError, match="duplicate candidate"):
        combined_collection(tmp_path / "invalid", [initial, duplicate])


def test_history_only_screen_does_not_index_candidate_questions():
    history = [{"id": "old", "prompt": "下雨天外出应该带什么？"}]
    rows = [example("a", history[0]["prompt"], "带一把雨伞。"),
            example("b", history[0]["prompt"], "可以带雨伞。")]
    full = check_overlap(rows, history)
    assert ["a", "b"] in full
    assert check_overlap(rows, history, historical_only=True) == [
        match for match in full if match[0].startswith("historical:")
    ]


def test_reviewer_retries_lost_leading_zero_without_relabeling(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_v5_sft_generalization as review

    tasks = [{"id": f"item-0010-{i}"} for i in range(3)]
    weights = tmp_path / "reviewer.gguf"
    singles = []

    def infer(port, system, prompt, schema, **kwargs):
        items = json.loads(prompt)
        if len(items) == 1:
            singles.append(items[0]["id"])
            assert schema["properties"]["rows"]["items"]["properties"]["id"]["enum"] == [items[0]["id"]]
        else:
            items = [{"id": item["id"].replace("0010", "010")} for item in items]
        return {"model": str(weights), "content": json.dumps({"rows": [
            {**item, "reason": "reviewed"} for item in items]})}

    monkeypatch.setattr(review, "inference", infer)

    def run():
        return review.groups(tmp_path, tasks, "test", {"reason": review.TEXT}, 0,
                             limit=700, model=review.REVIEWER, weights=weights)

    rows = run()
    assert [row["id"] for row in rows] == [item["id"] for item in tasks]
    assert run() == rows
    assert singles == [item["id"] for item in tasks]
    path = tmp_path / "0000.json"
    cached = json.loads(path.read_text())
    cached["rows"][0]["id"] = "item-010-0"
    path.write_text(json.dumps(cached))
    with pytest.raises(ValueError, match="cached model or item coverage"):
        run()
