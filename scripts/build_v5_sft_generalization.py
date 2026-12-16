#!/usr/bin/env python3
"""Synthesize and independently audit held-out generalization before SFT."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

from audit_v5_sft_local import REVIEWER, REVIEWER_SHA256
from generate_v5_sft_local import MODEL, WEIGHTS_SHA256, TEXT, inference, table, until_valid
from minillm.assessment_io import read_json, records
from minillm.corpus_utils import file_info, identity
from minillm.training_manifest import write_json
from minillm.v5_sft_data import (CHECKS, CONFIG, ROOT, check_overlap, frozen_manifest,
                                historical_admission_tasks, normalized, validate_messages, write_rows)
from minillm.v5_sft_evaluation import GENERALIZATION_QUOTAS, freeze_generalization
from minillm.v5_sft_experiment import base_assets
from minillm.v5_sft_provenance import reference as file_reference, verified_path

TEACH = """你正在编写简体中文单轮问答，答案用1至3个短句直答。根据 kind 执行：
fact_generalization：考相同具体事实，换语序和切入点，避开只替换一两个词。
expression_generalization：新人物、新内容和新情境，考相同交际意图或指令，别复用原题的实体或答案。
unseen_knowledge：给定主题下写可独立核对的冷门但稳定的基础事实，输出明确的问答。
fact 和 question 分别写具体事实族标签和问题族标签。严格按输入 id 返回。"""
AUDIT = """审查单轮中文评测题及其参考答案。先核实事实准确性、简体中文、自然度、相关性和完整性；
在 reason 中写出实际核实的事实或给出具体错误。再按类别判断锚点关系。
事实类问同一事实但必须是真正新问法；表达类使用全新情境且保持同一意图；未见知识类必须考最近训练题
均未询问的具体事实。历史参考题即使改写也不得复制。相同常识词不是污染。
用 accept 表示全部通过，reason 说明事实/意图和去重依据。输出相同 id。"""
TOPICS = ("陶瓷工艺", "古典乐器", "古代测量工具", "岩石鉴定", "海岸小生物", "地方民俗器物",
          "书籍装帧", "矿物用途", "植物传播方式", "近代发明", "地图常用符号", "建筑材料工艺",
          "纤维与纺织", "天文观测工具", "档案保存", "茶叶制法", "湿地生态", "地貌类型")


def groups(work, tasks, system, fields, port, *, limit, model, weights):
    work.mkdir(parents=True, exist_ok=True)
    binding = {"tasks": identity(tasks), "system": system, "model": model,
               "weights_path": str(weights.resolve())}
    profile = work / "profile.json"
    if profile.exists() and read_json(profile) != binding:
        raise ValueError(f"{work}: independently audited inputs changed")
    write_json(profile, binding)

    def run(group):
        index, items = group
        path = work / f"{index:04}.json"
        expected_ids = [item["id"] for item in items]
        if path.exists():
            saved = read_json(path)
            if saved["model"] != model or [row["id"] for row in saved["rows"]] != expected_ids:
                raise ValueError(f"{path}: cached model or item coverage differs")
            return saved["rows"]

        def parse(receipt, ids=expected_ids):
            if receipt["model"] != binding["weights_path"]:
                raise ValueError("loopback response came from a different model")
            rows = json.loads(receipt["content"])["rows"]
            if [row["id"] for row in rows] != ids:
                raise ValueError("changed item order/coverage")
            return rows

        rows = until_valid(path, path, lambda attempt: inference(
            port, system, json.dumps(items, ensure_ascii=False), table({"id": TEXT, **fields}, len(items)),
            seed=79000 + index * 10 + attempt, limit=limit, temperature=.45),
            parse)
        if rows is None and model == REVIEWER:
            # Retry only failed batches. Constrain the identifier, leaving every judgment to the reviewer.
            rows = []
            for position, item in enumerate(items):
                single = path.with_suffix(f".item-{position}.json")
                schema = table({"id": {"type": "string", "enum": [item["id"]]}, **fields}, 1)
                result = until_valid(single, single, lambda attempt: inference(
                    port, system, json.dumps([item], ensure_ascii=False), schema,
                    seed=190000 + index * 20 + position * 4 + attempt, limit=limit, temperature=.45),
                    lambda receipt: parse(receipt, [item["id"]]))
                if result is None:
                    raise ValueError(f"{single}: reviewer did not return a valid item")
                rows.extend(result)
        if rows is not None:
            rows = [{**row, **({"message_sha256": task["message_sha256"]} if "message_sha256" in task else {})}
                    for row, task in zip(rows, items, strict=True)]
            write_json(path, {"rows": rows, "model": model})
        return rows or []

    with ThreadPoolExecutor(max_workers=6) as pool:
        return [row for batch in pool.map(run, enumerate([tasks[i:i+3] for i in range(0, len(tasks), 3)]))
                for row in batch]


def nearest(reference, candidates, model_dir):
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cpu")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(device).eval()
    texts = [row["prompt"] for row in reference] + [row["question"] for row in candidates]
    vectors = []
    with torch.inference_mode():
        for i in range(0, len(texts), 64):
            tokens = tokenizer(texts[i:i+64], padding=True, truncation=True, max_length=128, return_tensors="pt")
            vectors.append(torch.nn.functional.normalize(model(**tokens.to(device)).last_hidden_state[:, 0], dim=-1))
        embeddings = torch.cat(vectors)
        scores = embeddings[len(reference):] @ embeddings[:len(reference)].T
        local = embeddings[len(reference):] @ embeddings[len(reference):].T
        local.fill_diagonal_(-1)
        return scores.topk(5).indices.tolist(), local.argmax(dim=1).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "review"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--embedding", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--round", type=int, default=0)
    args = parser.parse_args()
    if args.round < 0:
        parser.error("generalization supplement rounds start at one")
    expected_weights = WEIGHTS_SHA256 if args.stage == "generate" else REVIEWER_SHA256
    weights = file_info(args.weights)
    if weights["sha256"] != expected_weights:
        raise ValueError("generalization inference weights differ")
    settings = read_json(CONFIG)
    dataset = ROOT / settings["dataset"]
    tokenizer, _, _ = base_assets(settings)
    frozen = frozen_manifest(dataset, tokenizer, settings["max_seq_len"])
    train, val, test = (list(records(dataset / f"{split}.jsonl")) for split in ("train", "val", "test"))
    train_by_id = {row["id"]: row for row in train}
    rounds = [args.work, *(args.work / f"supplement-{n:03}" for n in range(1, args.round + 1))]
    work = rounds[-1]
    work.mkdir(parents=True, exist_ok=True)
    previous = read_json(rounds[-2] / "coverage.json") if args.round else None
    prior = list(records(verified_path(previous["selection"]))) if previous else []
    profile = work / f"{args.stage}-identity.json"
    binding = {"weights": weights, "dataset_content_id": frozen["content_id"],
               "model": MODEL if args.stage == "generate" else REVIEWER}
    if previous:
        if previous["dataset_content_id"] != frozen["content_id"]:
            raise ValueError("generalization supplement belongs to a different frozen corpus")
        binding["previous_selection"] = previous["selection"]
    if profile.exists() and read_json(profile) != binding:
        raise ValueError("generalization model/corpus identity changed")
    write_json(profile, binding)
    prompts = {}
    counts = Counter(row["topic_category"] for row in prior)
    rng = random.Random(42 + args.round)
    for kind, target in GENERALIZATION_QUOTAS.items():
        count = 180 if not args.round else 3 * (target - counts[kind])
        category = "基础世界知识" if kind == "fact_generalization" else "简单指令理解"
        pool = [r for r in train if len(r["messages"]) == 2 and r["topic_category"] == category]
        if kind == "unseen_knowledge":
            anchors = [None] * count
        else:
            rng.shuffle(pool)
            field = "question_family" if kind == "expression_generalization" else "fact_family"
            distinct = {}
            for row in pool:
                distinct.setdefault(row[field], row)
            preferred = {row["id"] for row in distinct.values()}
            used = {row.get("anchor_id") for row in prior if row["topic_category"] == kind}
            ranked = [*distinct.values(), *(row for row in pool if row["id"] not in preferred)]
            anchors = sorted(ranked, key=lambda row: row["id"] in used)[:count]
        for index, anchor in enumerate(anchors):
            key = f"{kind}-r{args.round:03}-{index:03}" if args.round else f"{kind}-{index:03}"
            prompts[key] = {"id": key, "kind": kind, **(
                {"anchor_id": anchor["id"], "anchor": anchor["messages"]} if anchor else
                {"topic": TOPICS[index % len(TOPICS)], "angle": index // len(TOPICS) + 1 + args.round * 10})}
    generated = work / "generated.json"
    if args.stage == "generate":
        rows = groups(work / "generation", list(prompts.values()), TEACH,
                      {key: TEXT for key in ("question", "answer", "fact", "question_family")},
                      args.port, limit=820, model=MODEL, weights=args.weights)
        write_json(generated, rows)
        return

    history = historical_admission_tasks()
    reference = [{"prompt": row["messages"][turn]["content"],
                  "reference": row["messages"][turn + 1]["content"]}
                 for row in (*train, *val, *test, *prior) for turn in range(0, len(row["messages"]), 2)] + history
    cases, raw = {}, []
    for row in read_json(generated):
        prompt = prompts[row["id"]]
        anchor = train_by_id.get(prompt.get("anchor_id"))
        chat = [{"role": "user", "content": row["question"].strip()},
                {"role": "assistant", "content": row["answer"].strip()}]
        try:
            validate_messages(chat)
        except ValueError:
            continue
        case = {"id": row["id"], "topic_category": prompt["kind"], "messages": chat,
                "fact_family": anchor["fact_family"] if prompt["kind"] == "fact_generalization" else normalized(row["fact"]),
                "question_family": anchor["question_family"] if prompt["kind"] == "expression_generalization"
                else normalized(row["question_family"]),
                "source": {"model": MODEL, "evidence": "archived generation requests and outputs"}}
        if anchor:
            case.update(anchor_id=anchor["id"], anchor_message_sha256=identity(anchor["messages"]))
        raw.append(row)
        cases[row["id"]] = case
    if not raw:
        raise ValueError("generalization generator produced no structurally valid candidates")
    neighbours, peers = nearest(reference, raw, args.embedding)
    review_inputs = [{**row, "kind": prompts[row["id"]]["kind"], "anchor": prompts[row["id"]].get("anchor"),
                      "message_sha256": identity(cases[row["id"]]["messages"]),
                      "comparisons": [{"question": reference[i]["prompt"], "answer": reference[i].get("reference")}
                                      for i in indexes], "nearest_candidate": raw[peer]["question"]}
                     for row, indexes, peer in zip(raw, neighbours, peers, strict=True)]
    reviewed = groups(work / "review", review_inputs, AUDIT, {"accept": {"type": "boolean"}, "reason": TEXT},
                      args.port, limit=620, model=REVIEWER, weights=args.weights)

    review_artifacts = {item["id"]: str(path.resolve()) for path in (work / "review").glob("[0-9][0-9][0-9][0-9].json")
                        for item in read_json(path)["rows"]}
    historical_flags = {b for a, b in check_overlap([*train, *val, *test, *prior, *cases.values()], history)
                        if a.startswith("historical:") or a not in cases}
    edges = {}
    for a, b in check_overlap(list(cases.values()), []):
        edges.setdefault(a, set()).add(b)
        edges.setdefault(b, set()).add(a)
    train_facts = {normalized(row["fact_family"]) for row in train}
    train_questions = {normalized(row["question_family"]) for row in train}
    selected = {row["id"]: row for row in prior}
    for verdict in reviewed:
        case = cases[verdict["id"]]
        key, kind = case["id"], case["topic_category"]
        if (not verdict["accept"] or not verdict["reason"].strip() or key in historical_flags
                or edges.get(key, set()) & selected.keys() or counts[kind] >= GENERALIZATION_QUOTAS[kind]
                or (kind != "fact_generalization" and case["fact_family"] in train_facts)
                or (kind != "expression_generalization" and case["question_family"] in train_questions)):
            continue
        case["review"] = {"message_sha256": identity(case["messages"]), "origin": "independent_model",
                          "reviewer": REVIEWER, "evidence": {"reason": verdict["reason"],
                                                          "artifact": review_artifacts[key]},
                          "checks": {criterion: "PASS" for criterion in
                                     (*CHECKS, "family_membership", "anchor_relationship")}}
        selected[key] = case
        counts[kind] += 1
    output = work / "reviewed.jsonl"
    if not output.exists():
        write_rows(output, selected.values())
    elif list(records(output)) != list(selected.values()):
        raise ValueError("generalization selection changed")
    write_json(work / "coverage.json", {"generated": len(raw), "reviewed": len(reviewed), "selected": dict(counts),
                                        "dataset_content_id": frozen["content_id"], "selection": file_reference(output)})
    if counts != GENERALIZATION_QUOTAS:
        print(f"Open generalization quotas after round {args.round}: {dict(counts)}", flush=True)
        raise SystemExit(42)
    evidence = [path for directory in rounds for path in
                (directory / "generated.json", directory / "review-identity.json", directory / "generate-identity.json",
                 *sorted((directory / "generation").glob("*.json")), *sorted((directory / "review").glob("*.json")))]
    freeze_generalization(output, dataset.with_name("generalization"), dataset, frozen, evidence)


if __name__ == "__main__":
    main()
