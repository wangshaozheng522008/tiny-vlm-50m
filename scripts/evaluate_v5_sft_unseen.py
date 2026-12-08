#!/usr/bin/env python3
"""Review the canonical SFT predictions with the independent local model."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch

from audit_v5_sft_local import REVIEWER, REVIEWER_SHA256
from generate_v5_sft_local import TEXT
from minillm.assessment_io import read_json, records
from minillm.corpus_utils import file_info, verify_file
from minillm.training_manifest import write_json
from minillm.v5_sft_data import CONFIG, ROOT, historical_tasks
from minillm.v5_sft_evaluation import (RUBRIC, TEST_NODES, _receipt, evaluate_experiment,
                                       knowledge_specs, test_receipt)
from minillm.v5_sft_experiment import _write_or_verify, base_assets

LANGUAGE_REVIEW = """独立评价简体中文回答，阅读实际对话和问题。参考回答仅为语义参考。
分别判断答复是否流畅、贴题、完整、事实正确、遵循指令、理解上下文。对不涉及事实或无追问的
情况，fact_accuracy/context_understanding 只有出现事实或上下文错误才填 false。写出具体理由。
逐条返回原 id。"""
OPTION_REVIEW = """独立核查知识题和备选答案。对于问题和填空分别核查标记答案的正确性；
排除同义或在同一条件下也成立的选项。评估错误选项对懂一点该领域的人是否有迷惑性，
说明干扰项为何错、正确答案是否唯一、是否有歧义或选项太容易。给出理由和 difficulty。
逐条返回原 id。"""


def review_stage(report, port, weights):
    from build_v5_sft_generalization import groups

    model = file_info(weights)
    if model["sha256"] != REVIEWER_SHA256:
        raise ValueError("independent reviewer weights differ")
    lock_path = report / "test-unlock.json"
    lock = read_json(lock_path)
    review = report / "independent-model-review"
    review.mkdir(exist_ok=True)
    boolean = {"type": "boolean"}
    _write_or_verify(review / "profile.json", {"lock": file_info(lock_path), "reviewer": REVIEWER,
                     "weights": model, "human_review": "PENDING", "language_prompt": LANGUAGE_REVIEW,
                     "knowledge_prompt": OPTION_REVIEW})
    option_tasks = [{"id": p["id"], "question": row["prompt"], "cloze": p["cloze"],
                     "answer": p["answer"], "distractors": p["distractors"]}
                    for p, row in knowledge_specs(historical_tasks()[1])]
    options = groups(review / "97-options", option_tasks, OPTION_REVIEW,
                     {"correct": boolean, "unique": boolean, "difficulty": {"enum": ["easy", "medium", "hard"]},
                      "reason": TEXT}, port, limit=650, model=REVIEWER, weights=weights)
    write_json(review / "97-options-summary.json",
               {"reviewed": len(options), "expected": len(option_tasks), "judgments": options,
                "status": "COMPLETE" if len(options) == len(option_tasks) else "PENDING",
                "human_review": "PENDING"})
    if len(options) != len(option_tasks):
        raise ValueError("independent 97-question option review is incomplete")

    outputs = {}
    nodes = ("base20m", "epoch1", "epoch2", "epoch3", "best_fp32", "best_int4")
    for name in nodes:
        validation = report / "evaluation" / name
        validation_manifest = read_json(validation / "manifest.json")
        verify_file(validation / "manifest.json", lock["inputs"][f"validation_{name}"]["file"])
        _receipt(validation, validation_manifest["binding"])
        splits = [("val", validation), ("generalization", validation)]
        if name in TEST_NODES:
            test = report / "test" / name
            test_receipt(lock_path, lock, name, test)
            splits.append(("test", test))
        for split, directory in splits:
            tasks = []
            for suffix in ("", "-generated"):
                for prediction in records(directory / f"chat-{split}{suffix}.jsonl"):
                    if prediction["strategy"] != "greedy" or (suffix and prediction["turn"] == 1):
                        continue
                    tasks.append({"id": f"{prediction['id']}:{prediction['turn']}{suffix}",
                                  "category": prediction["category"], "context": prediction["context"], "turn": prediction["turn"],
                                  "prompt": prediction["prompt"], "reference": prediction["reference"],
                                  "answer": prediction["text"]})
            by_id = {task["id"]: task for task in tasks}
            judgments = groups(review / f"{split}-{name}", tasks, LANGUAGE_REVIEW,
                               {**{criterion: boolean for criterion in RUBRIC}, "reason": TEXT}, port, limit=700, model=REVIEWER, weights=weights)
            populations = defaultdict(list)
            for row in judgments:
                task = by_id[row["id"]]
                populations["overall"].append(row)
                populations[task["category"]].append(row)
                if task["turn"] > 1:
                    populations[f"{task['context']}_history_followup"].append(row)
            outputs[f"{split}-{name}"] = {"reviewed": len(judgments), "expected": len(tasks), "subsets": {
                key: {"count": len(rows), **{criterion: mean(row[criterion] for row in rows) for criterion in RUBRIC}}
                for key, rows in populations.items()}}
            write_json(review / "language-summary.json", {"results": outputs, "human_review": "PENDING"})
            if len(judgments) != len(tasks):
                raise ValueError(f"{name} {split}: independent language review is incomplete")
    write_json(review / "completion.json", {"status": "COMPLETE", "human_review": "PENDING",
                                            "protocol_lock": file_info(lock_path),
                                            "language": file_info(review / "language-summary.json"),
                                            "knowledge": file_info(review / "97-options-summary.json")})


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "review"))
    parser.add_argument("--port", type=int, default=18145)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    settings = read_json(CONFIG)
    torch.set_num_threads(settings["threads"])
    report = ROOT / settings["report"]
    report.mkdir(parents=True, exist_ok=True)
    with (report / ".experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "generate":
            evaluate_experiment(settings, base_assets(settings), report,
                                (ROOT / settings["dataset"]).with_name("generalization"))
        elif args.weights:
            review_stage(report, args.port, args.weights)
        else:
            parser.error("--weights is required for the independent review")


if __name__ == "__main__":
    main()
