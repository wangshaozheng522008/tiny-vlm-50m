#!/usr/bin/env python3
"""Review the canonical SFT predictions with the independent local model."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import torch

from audit_v5_sft_local import REVIEWER, REVIEWER_SHA256
from generate_v5_sft_local import TEXT
from minillm.assessment_io import read_json, records
from minillm.checkpoint import atomic_write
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
                                            "results": file_info(report / "results.json"),
                                            "comparisons": file_info(report / "paired-test-examples.json"),
                                            "language": file_info(review / "language-summary.json"),
                                            "knowledge": file_info(review / "97-options-summary.json")})



def update_experiment_document(settings, report):
    """Write actual measurements after all inference and independent review complete."""
    data = read_json(ROOT / settings["dataset"] / "manifest.json")["identity"]
    training = read_json(report / "training-complete.json")
    diagnosis = read_json(report / "diagnostic-result" / "result.json")
    lock = read_json(report / "test-unlock.json")
    results = read_json(report / "results.json")
    reviews = report / "independent-model-review"
    completion = read_json(reviews / "completion.json")
    verify_file(reviews / "language-summary.json", completion["language"])
    verify_file(reviews / "97-options-summary.json", completion["knowledge"])
    verify_file(report / "test-unlock.json", completion["protocol_lock"])
    verify_file(report / "results.json", completion["results"])
    verify_file(report / "paired-test-examples.json", completion["comparisons"])
    if (completion["status"] != "COMPLETE" or diagnosis["gate"]["status"] != "PASS"
            or set(results["test"]) != set(TEST_NODES)):
        raise ValueError("formal experiment measurements or independent review are incomplete")
    language = read_json(reviews / "language-summary.json")["results"]
    options = read_json(reviews / "97-options-summary.json")["judgments"]
    comparisons = read_json(report / "paired-test-examples.json")
    if len(comparisons) != 30 or len(options) != 97:
        raise ValueError("wrong number of fixed comparisons or historical judgments")

    def table(headers, rows):
        def cell(value):
            return str(value).replace("|", "&#124;").replace("\n", "<br>")

        return ["| " + " | ".join(map(cell, row)) + " |" for row in
                (headers, ("---",) * len(headers), *rows)]

    def greedy(rows, subset="all"):
        return next(row for row in rows if row["strategy"] == "greedy" and row["subset"] == subset)

    def pct(value):
        return f"{value:.2%}"

    def perplexity(value):
        return "溢出" if value is None else f"{value:.2f}"

    gate = diagnosis["gate"]
    stats = data["statistics"]
    audit = data["audit"]
    candidates = sum(audit["candidate_reviews"].values())
    usage_path = Path(data["candidates"]["path"]).parent / "manifest.json"
    usage = read_json(usage_path).get("new_usage", {}) if usage_path.exists() else {}
    title = "## 正式实验实测报告"
    lines = [
        title, "",
        f"冻结语料包含 {candidates:,} 条结构合格候选，最终发布 6,000 条，冻结保留率 {6000/candidates:.2%}。"
        f"独立审核覆盖 {audit.get('reviewed', '见审核 Manifest')} 条，其中 {audit.get('independent_pass', '见审核 Manifest')} 条内容审核通过。",
        f"本地批次报告记录 {usage.get('requests_with_usage', '见批次清单')} 个有用量的请求，"
        f"输入 {usage.get('prompt_tokens', '见批次清单')} Token，输出 {usage.get('completion_tokens', '见批次清单')} Token。"
        "使用本地 Qwen 的批次外部生成 API 开销为 0。", "",
        *table(("集合", "样本", "多轮", "输入 Token", "Assistant 监督 Token"),
               [(name, row["examples"], row["multiturn"], row["input_tokens"], row["assistant_tokens"])
                for name, row in stats.items()]), "",
        f"正式诊断经过 160 次更新后，Assistant Loss {gate['assistant_loss']:.6f}，"
        f"逐字复现 {gate['greedy_exact']}/32，正常结束 {gate['normal_end']}/32。"
        f"NaN/Inf 事件 {gate['nonfinite']}，角色边界错误 {gate['role_errors']}。", "",
        f"正式训练完成 {training['steps']:,} 次更新，最终一次运行耗时 {training['seconds']:,.2f} 秒。"
        f"日志覆盖的优化更新合计 {training['optimizer_step_seconds']:,.2f} 秒，"
        f"累计输入 {training['cumulative_input_tokens']:,} Token，"
        f"累计 Assistant 监督 {training['cumulative_assistant_tokens']:,} Token，"
        f"峰值分配 {training['max_logged_gpu_mb']:,.1f} MiB。", "",
        f"Validation 选中第 {lock['selection']['step']:,} 步，FP32 SHA256 为 "
        f"`{lock['selection']['file']['sha256']}`。对应 INT4 共 {results['int4_bytes']:,} 字节。", "",
        "### 统一 Validation 与历史测量", "",
    ]
    validation = results["validation_and_generalization"]
    lines += table(("节点", "Assistant Loss", "PPL", "V5 Val Loss", "历史自由问答",
                    "自由填空", "Chat 候选排名", "填空候选排名"),
                   [(node, f"{item['loss']['val']['loss']:.6f}", perplexity(item["loss"]["val"]["perplexity"]),
                     f"{item['loss']['original_v5_val']['loss']:.6f}",
                     item["knowledge"]["free_chat_correct"], item["knowledge"]["free_cloze_correct"],
                     item["knowledge"]["choice_correct"]["chat"], item["knowledge"]["choice_correct"]["cloze"])
                    for node, item in validation.items()])
    difficulties = Counter(r["difficulty"] for r in options)
    lines += ["", f"97 题按选项数计算的平均随机命中率为 {validation['base20m']['knowledge']['mean_chance']:.2%}。"
              f"独立模型判定正确选项有效 {sum(r['correct'] for r in options)}/97，答案唯一 "
              f"{sum(r['unique'] for r in options)}/97，干扰项难度为易 {difficulties['easy']}、"
              f"中 {difficulties['medium']}、难 {difficulties['hard']}。"
              "排名使用每 Token 平均条件对数概率，受提示表述、选项词频和干扰项难度影响。", "",
              "### Test 与模型审核", ""]
    rows = []
    for node, item in results["test"].items():
        chat = greedy(item["chat"]["reference_history"])
        rows.append((node, f"{item['loss']['loss']:.6f}", perplexity(item["loss"]["perplexity"]),
                     *[pct(chat[k]) for k in ("end_of_turn", "role_confusion", "token_4gram_repeat_ratio",
                                               "character_3gram_repeat_ratio", "train_overlap_12_chars")]))
    lines += table(("节点", "Assistant Loss", "PPL", "正常结束", "角色混淆",
                    "Token 四元组重复", "字符三元组重复", "训练答案匹配"), rows)
    lines += ["", "下表为独立模型对 Greedy 回复的评判。人审状态为 `PENDING`。", ""]
    review_rows = []
    labels = {"overall": "全体", "fact_generalization": "事实泛化",
              "expression_generalization": "表达泛化", "unseen_knowledge": "SFT 未见知识",
              "reference_history_followup": "参考历史追问",
              "generated_history_followup": "模型历史追问", "基础世界知识": "基础世界知识"}
    for key, assessment in language.items():
        for subset, means in assessment["subsets"].items():
            if subset in labels:
                review_rows.append((key, labels[subset], means["count"], *[pct(means[k]) for k in RUBRIC]))
    lines += table(("集合及节点", "子集", "回合数", "相关", "流畅", "完整", "事实", "遵循", "上下文"), review_rows)
    lines += ["", "### 固定 Test 对照", ""]
    lines += table(("ID", "问题", "参考", *TEST_NODES),
                   [(case["id"], case["question"], case["reference"],
                     *[case["responses"][name] for name in TEST_NODES]) for case in comparisons])
    path = ROOT / "docs/v5-language-sft-5k.md"
    previous = path.read_text(encoding="utf-8").split("\n" + title + "\n", maxsplit=1)[0].rstrip()
    contents = (previous + "\n\n" + "\n".join(lines) + "\n").encode()
    atomic_write(path, lambda handle: handle.write(contents))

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
            update_experiment_document(settings, report)
        else:
            parser.error("--weights is required for the independent review")


if __name__ == "__main__":
    main()
