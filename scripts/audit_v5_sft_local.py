#!/usr/bin/env python3
"""Independent model review, semantic screening and quota selection for local SFT."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

from generate_v5_sft_local import TEXT, UNIT_SIZE, WEIGHTS_SHA256, inference, table, until_valid
from minillm.assessment_io import read_json, records, report_directory
from minillm.corpus_utils import file_info, identity, verify_file
from minillm.training_manifest import write_json
from minillm.v5_sft_data import (CHECKS, CONFIG, FAMILIES, QUOTAS, ROOT, check_overlap, freeze,
                                historical_admission_tasks, normalized, write_rows)
from minillm.v5_sft_experiment import base_assets
from minillm.v5_sft_provenance import reference, replay_batch, verified_path, verify_candidates

REVIEWER = "unsloth/Qwen3.5-4B-GGUF:Q4_K_M@e87f176479d0855a907a41277aca2f8ee7a09523"
REVIEWER_SHA256 = "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"
REVIEWER_SOURCE = "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523"
REVIEW_SYSTEM = """审查简体中文聊天训练数据。逐条独立判断。dialogue 的第1句是用户，第2句是助手，后两句若有则为下一轮。
不要替模型改写原句。reason 用25字左右指出原句的关键细节和问题；确实答得好就指出实际完成了什么，而不是说“符合逻辑”。
检查顺序：1. 用户实际说的像聊天吗？“某人想提议……”这种写作说明是 style。2. 两句里的“我”是不同的人。
先分别判断哪一方借出、借入或执行动作；本该用户做、答案却说“我来还给你”，这种是 role。
3. 答案中的线路、楼栋标志、实时状态和其他人能否食用等，用户没提供就不能断言或猜测；这些是 fabrication。
同屋可以答应帮忙拿东西，但不能无证据说明陌生地址的具体门牌。天气、配料等缺失应明确说不确定。
4. 用户要求写一句，答案须实际给出正文；缺正文是 instruction。事实错是 factual，答错问题是 relevance。
多轮才检查上一句的指代和条件是否对应，错则 context。上述问题都没有，才填 none；答案不必复述用户每个词。
好例：用户“帮我把门打开一下？”助手“行，我去开。”正确承诺可以做的动作，issue=none。
坏例：用户“我把你借给我的笔放前台还你，行吗？”助手“可以，我会把它还你。”助手说自己还，issue=role。
坏例：用户“我能带这包给室友吃吗？不清楚里面有什么。”助手“他应该没事，带去吧。”无配料信息猜他人能吃，issue=fabrication。
fact_family、question_family、dialogue_family 各给一个具体简短的标签，近义问法对相同事实采用相同标签。"""
GROUNDING_SYSTEM = """只核对一段聊天。把用户的“我”记作用户，把助手的“我”记作助手。
role 仅用于同一动作被写成由另一方执行。例：用户说“你结账，我去拿车”，助手说“好，我结账”，是 none。
用户和助手分别做不同动作，或者助手答应帮用户做事，都不是角色颠倒。
fabrication 指原文缺少地点、线路、门牌、标记、配料或人物状态，却用具体的无依据细节回答。
条件性建议和要求查证是 none。给出不确定性后再断言未知事实，仍是 fabrication。
先写 reason 说明依据。判错时，answer_quote 原样复制助手原句中能证明错误的连续片段，不能改写。
通过时，answer_quote 可以为空。只有 role、fabrication、none 三种结论。"""
PAIR_SYSTEM = """盲审同一中文用户提问下两个模型的回答。参考答案是语义或指令参考，允许另一种正确的自然说法。
分别判断回答是否相关、语义正确、尊重格式条件、对信息不足处理得当。明显复读、乱答、角色错位或没有答到点都不通过。
若两者各有得失，可判平。给出两边具体理由。输出每题的编号、A和B是否达标以及偏好。"""
SIMILARITY_SYSTEM = """检查两条中文问题是否是同一件事的改写或询问同一具体事实。如果只共享宽泛主题，实际请求、
事实、对象或所需条件有实质区别，就不是同一问题。判断时核对问法、参考答案、核心事实；共用答案本身不算重复。逐对返回判断和理由。"""
BGE = "https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620"
SUPPLEMENT_TOPICS = {
    "train": (
        ("搬家打包分工", "室友临时换班", "同事共享工作台", "村集市摊位协作"),
        ("树皮与年轮", "汛期与河道", "贝类生长", "灌溉和农具"),
        ("木材吸湿", "布料磨损", "临时通风", "盛水容器原理"),
        ("把邻里口头安排改成便条", "从种植说明取出两项条件", "改写共享物品通知"),
        ("不了解楼内设备状态", "缺少材料的修补问题", "缺少日期的旧活动消息"),
    ),
    "val": (
        ("洗衣店取件", "楼道施工协调", "窗帘到货交接", "社区食堂帮忙"),
        ("果树授粉", "古道运输工具", "竹类生长", "昆虫展翅"),
        ("透气织物", "柔软和回弹", "低温使胶料变硬"),
        ("将手工课约定改写成口头通知", "从报名条件中提取限制"),
        ("没有营业告示的小摊", "缺少尺寸的窗帘安装"),
    ),
    "test": (
        ("手工课借工具与归还", "展览换座和寄存", "琴房预约与共用", "手作材料互换"),
        ("陶器成形", "沙丘移动", "传统制纸", "松果开合"),
        ("斜面滚落", "乐器共鸣", "干湿和防滑"),
        ("归纳排练变更", "按条件改写入场提示"),
        ("缺少标牌的电池兼容性", "没有来源的展期变化"),
    ),
}


def collection_manifests(work):
    profile = read_json(work / "generation/generation-profile.json")
    paths = [work / "original-manifests" / f"{b['id']}.json" for b in profile["batch_plan"]]
    receipt = read_json(work / "collected/manifest.json")
    return paths + [verified_path(ref) for ref in receipt["supplemental_manifests"]]


def collect(generation, previous, work, *, supplemental=False):
    output = work / "collected"
    profile_path = generation / "generation-profile.json"
    profile = read_json(profile_path)
    registry = work / "original-manifests"
    manifest_paths = [registry / f"{batch['id']}.json" for batch in profile["batch_plan"]]
    if output.exists():
        receipt = read_json(output / "manifest.json")
        verify_file(output / "candidates.jsonl", receipt["candidates"])
        verify_candidates(output / "candidates.jsonl", [reference(path) for path in manifest_paths]
                          + receipt["supplemental_manifests"])
        return output / "candidates.jsonl"

    registry.mkdir(exist_ok=True)
    authorization = registry / "authorization.json"
    write_json(authorization, {"model": profile["model"], "scope": "training_allowed",
                               "historical_answers_visible": profile["historical_answers_visible"],
                               "source": profile["model_source"], "evidence": {"license": profile["license"]}})
    weights = reference(previous.parent / "local-inference" / "Qwen3-4B-Q4_K_M.gguf")
    if weights["file"]["sha256"] != WEIGHTS_SHA256:
        raise ValueError("unexpected local generation weights")
    verified_weights = {identity(weights)}
    gathered, units = [], []
    for batch, manifest in zip(profile["batch_plan"], manifest_paths, strict=True):
        originals = [reference(generation / batch["id"] / f"{unit:02}.json")
                     for unit in range(batch["count"] // UNIT_SIZE)]
        units.extend(originals)
        attempts = {}
        for original in originals:
            source = Path(original["path"])
            for row in read_json(source)["rows"]:
                position = row["generation"]["position"]
                attempts[row["id"]] = [
                    reference(path) for path in sorted(source.parent.glob(f"{source.stem}.row-{position:02}.attempt-*.json"))]
        write_json(manifest, {"schema_version": 2, "mode": "local", "batch": batch, "model": profile["model"],
                              "authorization": reference(authorization), "profile": reference(profile_path),
                              "weights": weights, "originals": originals, "attempts": attempts})
        _, candidates = replay_batch(manifest, verified_weights=verified_weights)
        gathered.extend(candidates)
    usage = Counter()
    unknown = 0
    for path in sorted(generation.glob("*/*.attempt-*.json")):
        raw = read_json(path)
        if not raw.get("usage"):
            unknown += 1
            continue
        usage.update({key: raw["usage"][key] for key in ("prompt_tokens", "completion_tokens")})
        usage["requests_with_usage"] += 1
    prior = []
    offline = [] if supplemental else sorted(previous.glob("*/manifest.json"))
    for path in offline:
        if read_json(path)["schema_version"] == 2:
            _, candidates = replay_batch(path)
            if list(records(path.parent / "candidates.jsonl")) != candidates:
                raise ValueError(f"{path}: offline import differs from its source")
            prior.append(reference(path))
            gathered.extend(candidates)
    if len(gathered) < (1 if supplemental else 8000) or len({r["id"] for r in gathered}) != len(gathered):
        raise ValueError(f"insufficient or duplicate candidates in {work}: {len(gathered)}")
    with report_directory(output) as staged:
        write_rows(staged / "candidates.jsonl", gathered)
        write_json(staged / "manifest.json", {"generation": file_info(generation / "generation-profile.json"),
                   "units_sha256": identity(units), "supplemental_manifests": prior, "new_usage": dict(usage),
                   "new_receipts_without_usage": unknown, "external_api_calls": 0,
                   "counts": dict(Counter(r["split"] for r in gathered)), "rows": len(gathered),
                   "candidates": file_info(staged / "candidates.jsonl")})
    return output / "candidates.jsonl"


def audit_group(directory, index, group, port, reviewer_path):
    path = directory / f"{index:05}.json"
    batch_id = identity([(row["id"], row["message_sha256"]) for row in group])
    if path.exists():
        existing = read_json(path)
        if existing["binding"] != batch_id:
            raise ValueError("independent review group changed")
        return existing["decisions"]
    payload = [{"id": i, "category": r["topic_category"],
                "dialogue": [m["content"] for m in r["messages"]]} for i, r in enumerate(group, 1)]
    issues = ("none", "fabrication", "role", "instruction", "factual", "relevance", "style", "context")
    fields = {"id": {"type": "integer", "minimum": 1, "maximum": len(group)},
              "reason": TEXT, "issue": {"enum": list(issues)}, **{key: TEXT for key in FAMILIES}}
    def parse(receipt):
        if receipt.get("model") != reviewer_path:
            raise ValueError("judgment did not come from the configured reviewer")
        results = json.loads(receipt["content"])["rows"]
        if len(results) != len(group) or {r["id"] for r in results} != set(range(1, len(group)+1)):
            raise ValueError("wrong review coverage")
        if any(not r["reason"].strip() or r["issue"] not in issues for r in results):
            raise ValueError("unsupported judgment")
        return sorted(results, key=lambda r: r["id"])

    verdicts = until_valid(path, path, lambda n: inference(port, REVIEW_SYSTEM, json.dumps(payload, ensure_ascii=False),
                           table(fields, len(group)), seed=42000+index*5+n, limit=750, temperature=.15), parse)
    checks = {}
    for item in (verdicts or ()):
        if item["issue"] != "none":
            continue
        number = item["id"]
        followup = path.with_suffix(f".grounding-{number}.json")
        messages = group[number - 1]["messages"]
        turns = [{"用户原句": user["content"], "助手原句": assistant["content"]}
                 for user, assistant in zip(messages[::2], messages[1::2], strict=True)]
        answer_texts = [turn["助手原句"] for turn in turns]
        issue_types = ("none", "role", "fabrication")
        audit_fields = {"id": fields["id"], "reason": {**TEXT, "maxLength": 55},
                        "answer_quote": {"type": "string", "maxLength": 45},
                        "issue": {"enum": list(issue_types)}}

        def parse_grounding(receipt):
            if receipt.get("model") != reviewer_path:
                raise ValueError("grounding check did not come from the configured reviewer")
            rows = json.loads(receipt["content"])["rows"]
            if len(rows) != 1:
                raise ValueError("wrong grounding review coverage")
            result = rows[0]
            if (result["id"] != number or len(normalized(result["reason"])) < 5
                    or result["issue"] not in issue_types):
                raise ValueError("invalid grounding judgment")
            quote = result["answer_quote"].strip()
            if result["issue"] != "none" and (not quote or not any(quote in text for text in answer_texts)):
                raise ValueError("grounding judgment must cite the answer verbatim")
            return result

        checks[number] = until_valid(followup, followup, lambda n: inference(
            port, GROUNDING_SYSTEM, json.dumps([{"id": number, "turns": turns}], ensure_ascii=False),
            table(audit_fields, 1), seed=52000+index*10+number*4+n, limit=310, temperature=.1),
            parse_grounding)

    decisions = []
    for verdict, row in zip(verdicts or (), group):
        first_issue = verdict["issue"]
        grounding = checks.get(verdict["id"])
        if first_issue == "none" and grounding is None:
            continue
        if grounding and grounding["issue"] != "none":
            verdict = {**verdict, "reason": grounding["reason"], "issue": grounding["issue"]}
        decisions.append({**verdict, "candidate": row["id"], "accept": verdict["issue"] == "none",
                          "quality_issue": first_issue, "grounding": grounding,
                          "message_sha256": row["message_sha256"]})
    write_json(path, {"binding": batch_id, "model": REVIEWER, "decisions": decisions})
    return decisions


def independent_review(rows, directory, port, workers, weights):
    directory.mkdir(parents=True, exist_ok=True)
    weight_info = file_info(weights)
    reviewer_path = str(weights.resolve())
    if weight_info["sha256"] != REVIEWER_SHA256:
        raise ValueError("independent reviewer weights differ")
    profile = {"model": REVIEWER, "weights": weight_info, "system": REVIEW_SYSTEM,
               "model_source": REVIEWER_SOURCE, "grounding_system": GROUNDING_SYSTEM, "reviewer_path": reviewer_path,
               "input": identity([(r["id"], r["message_sha256"]) for r in rows]), "batch_size": 2}
    profile_path = directory / "profile.json"
    if profile_path.exists() and read_json(profile_path) != profile:
        raise ValueError("review profile changed")
    write_json(profile_path, profile)
    groups = [rows[i:i+2] for i in range(0, len(rows), 2)]
    decisions = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(lambda args: audit_group(directory, *args, port, reviewer_path), enumerate(groups)), 1):
            decisions.update({row["candidate"]: row for row in result})
            if i % 20 == 0 or i == len(groups):
                progress = {"groups": i, "planned_groups": len(groups), "reviewed": len(decisions),
                            "accepted": sum(row["accept"] for row in decisions.values())}
                write_json(directory / "progress.json", progress)
                print(progress, flush=True)
    return decisions


def calibrate_reviewer(previous, work, port, workers, weights):
    source = previous / "qwen-train-001/candidates.jsonl"
    # These labels come from the recorded independent review of the actual pilot.
    expected = {2: True, 4: False, 6: False, 10: True, 17: False,
                21: True, 35: True, 39: False, 54: True, 55: False}
    prefix = "qwen-train-001-"
    expected = {f"{prefix}{key:03}": value for key, value in expected.items()}
    rows = [row for row in records(source) if row["id"] in expected]
    if len(rows) != len(expected):
        raise ValueError("reviewer calibration controls are missing")
    directory = work / "review-calibration"
    judgments = independent_review(rows, directory, port, workers, weights)
    correct = Counter()
    for key, gold in expected.items():
        if key in judgments and judgments[key]["accept"] == gold:
            correct["pass" if gold else "reject"] += 1
    ready = correct["pass"] >= 4 and correct["reject"] >= 4
    receipt = {"status": "READY" if ready else "REJECTED", "controls": file_info(source),
               "weights": file_info(weights), "system_sha256": identity([REVIEW_SYSTEM, GROUNDING_SYSTEM]),
               "expected": expected, "correct": dict(correct), "judgments": judgments}
    write_json(directory / "result.json", receipt)
    if not ready:
        raise RuntimeError("independent reviewer did not pass calibration controls")


def semantic_screen(rows, history, model_dir, out):
    import torch
    from transformers import AutoModel, AutoTokenizer

    checkpoints = {p.name: file_info(p) for p in model_dir.iterdir() if p.is_file()}
    history_views = []
    for j, row in enumerate(history):
        history_views.append((j, row["prompt"]))
        if isinstance(row.get("reference"), str):
            history_views.append((j, row["prompt"] + " " + row["reference"]))
    chats = [" ".join(m["content"] for m in row["messages"] if m["role"] == "user") for row in rows]
    turn_views = [(i, m["content"] + " " + row["messages"][turn + 1]["content"])
                  for i, row in enumerate(rows) for turn, m in enumerate(row["messages"]) if m["role"] == "user"]
    texts = [text for _, text in history_views] + chats + [text for _, text in turn_views]
    binding = {"source": BGE, "files": checkpoints, "input": identity(texts),
               "history_views": identity(history_views), "turn_views": identity(turn_views),
               "cross_split_threshold": .93, "same_split_threshold": .962,
               "historic_review_min": .75, "cross_split_review_min": .79}
    if out.exists():
        prior = read_json(out)
        if prior["binding"] != binding:
            raise ValueError("semantic screening identity changed")
        return prior
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(device).eval()
    vectors = []
    with torch.inference_mode():
        for i in range(0, len(texts), 64):
            inputs = tokenizer(texts[i:i+64], padding=True, truncation=True, max_length=128, return_tensors="pt")
            output = model(**inputs.to(device)).last_hidden_state[:, 0]
            vectors.append(torch.nn.functional.normalize(output, dim=-1))
        embedding = torch.cat(vectors)
        history_vectors = embedding[:len(history_views)]
        candidates = embedding[len(history_views):len(history_views) + len(rows)]
        turns = embedding[len(history_views) + len(rows):]
        history_matches = {}
        for vectors, owners in ((candidates, range(len(rows))), (turns, [i for i, _ in turn_views])):
            for start in range(0, len(owners), 256):
                scores = vectors[start:start+256] @ history_vectors.T
                for i, j in (scores >= binding["historic_review_min"]).nonzero().tolist():
                    pair = history_views[j][0], owners[start+i]
                    history_matches[pair] = max(history_matches.get(pair, 0), float(scores[i, j]))
        borderline = [[f"historical:{history[j]['id']}", rows[i]["id"], score]
                      for (j, i), score in sorted(history_matches.items())]
        edges = []
        split_codes = torch.tensor([("train", "val", "test").index(row["split"]) for row in rows], device=device)
        for start in range(0, len(rows), 128):
            block = candidates[start:start+128] @ candidates.T
            pairs = (block >= binding["cross_split_threshold"]).nonzero().tolist()
            for i, j in pairs:
                left = start + i
                if left >= j:
                    continue
                cross = rows[left]["split"] != rows[j]["split"]
                score = float(block[i, j])
                if cross or score >= binding["same_split_threshold"]:
                    edges.append([rows[left]["id"], rows[j]["id"], score])
            cross = block.masked_fill(split_codes[start:start+len(block), None] == split_codes[None, :], -1)
            nearest = cross.max(dim=1)
            for i, (score, j) in enumerate(zip(nearest.values.tolist(), nearest.indices.tolist()), start):
                if rows[i]["split"] != "train" and binding["cross_split_review_min"] <= score < binding["cross_split_threshold"]:
                    borderline.append([rows[i]["id"], rows[j]["id"], score])
    result = {"binding": binding, "edges": edges, "borderline": borderline}
    write_json(out, result)
    return result


def resolve_similarity(work, rows, history, semantic, port, workers):
    directory = work / "similarity-review"
    directory.mkdir(exist_ok=True)
    texts = {f"historical:{row['id']}": row["prompt"] + (
        " / 参考答案：" + row["reference"] if isinstance(row.get("reference"), str) else "")
        for row in history}
    texts.update({row["id"]: " / ".join(m["content"] for m in row["messages"])
                  for row in rows})
    pairs = semantic["borderline"]
    write_json(directory / "profile.json", {"model": REVIEWER, "system": SIMILARITY_SYSTEM,
                                             "semantic": file_info(work / "semantic-screen.json")})

    def group_job(item):
        index, group = item
        path = directory / f"{index:04}.json"
        if path.exists():
            return read_json(path)["decisions"]
        query = [{"id": i, "first": texts[a], "second": texts[b]} for i, (a, b, _) in enumerate(group, 1)]
        fields = {"id": {"type": "integer"}, "duplicate": {"type": "boolean"}, "reason": TEXT}
        def parse(receipt):
            parsed = json.loads(receipt["content"])["rows"]
            if len(parsed) != len(group) or {v["id"] for v in parsed} != set(range(1, len(group)+1)):
                raise ValueError("incomplete semantic-pair coverage")
            return sorted(parsed, key=lambda v: v["id"])
        result = until_valid(path, path, lambda n: inference(port, SIMILARITY_SYSTEM,
                   json.dumps(query, ensure_ascii=False), table(fields, len(group)), seed=27000+index*5+n,
                   limit=360, temperature=.10), parse)
        decisions = [{"pair": raw, "judgment": judgment} for raw, judgment in zip(
                     group, result or [None] * len(group), strict=True)]
        write_json(path, {"decisions": decisions})
        return decisions

    groups = [pairs[i:i+6] for i in range(0, len(pairs), 6)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        decisions = [row for group in pool.map(group_job, enumerate(groups)) for row in group]
    write_json(work / "semantic-review.json",
               {"pairs": len(pairs), "reviewed": sum(d["judgment"] is not None for d in decisions),
                "unresolved_or_duplicate": [d["pair"] for d in decisions
                    if d["judgment"] is None or d["judgment"]["duplicate"]]})


def pick(rows, decisions, lexical, semantic):
    forbidden = {rid for rid, result in decisions.items() if not result["accept"]}
    edges = defaultdict(set)
    for a, b, *_ in [*lexical, *semantic["edges"], *semantic["resolved_exclusions"]]:
        if a.startswith("historical:"):
            forbidden.add(b)
        elif a == b:
            forbidden.add(a)
        else:
            edges[a].add(b)
            edges[b].add(a)
    by_split = defaultdict(list)
    for row in rows:
        rid = row["id"]
        if rid in decisions and rid not in forbidden:
            review = decisions[rid]
            canonical = {key: normalized(review[key]) for key in FAMILIES}
            if all(canonical.values()):
                by_split[row["split"]].append((row, canonical))
    owners, used, selected = {}, set(), {}
    remaining = {}
    for split in ("test", "val", "train"):
        pool = by_split[split]
        # Stable round robin across the batches preserves topic diversity.
        batch_counts = Counter()
        ranked = []
        for row, family in sorted(pool, key=lambda pair: (pair[0]["generation"]["batch"], identity(pair[0]["id"]))):
            batch = row["generation"]["batch"]
            batch_counts[batch] += 1
            ranked.append((batch_counts[batch], identity(row["id"]), row, family))
        ranked.sort(key=lambda entry: entry[:2])
        target = QUOTAS[split]
        budget = {(category, flag): round(n * .10) if flag else n - round(n * .10)
                  for category, n in target.items() for flag in (False, True)}
        for _, _, row, family in ranked:
            rid = row["id"]
            key = row["topic_category"], len(row["messages"]) > 2
            if (budget[key] <= 0 or edges[rid] & used
                    or any(owners.get((k, v), split) != split for k, v in family.items())):
                continue
            used.add(rid)
            selected[rid] = family
            budget[key] -= 1
            owners.update({(k, v): split for k, v in family.items()})
        remaining[split] = {f"{category}|{'multi' if flag else 'single'}": count
                            for (category, flag), count in budget.items() if count}
    return selected, remaining


def supplement_dir(work, number):
    return work / f"supplement-{number:03}"


def admission_dir(work, number):
    return supplement_dir(work, number) / "admission" if number else work


def combined_collection(work, sources):
    """Keep original candidate and review checkpoints immutable across supplement rounds."""
    output = work / "collected"
    manifests = [source / "collected/manifest.json" for source in sources]
    binding = [reference(path) for path in manifests]
    if output.exists():
        receipt = read_json(output / "manifest.json")
        if receipt["collections"] != binding:
            raise ValueError("supplemental collection sources changed")
        verify_file(output / "candidates.jsonl", receipt["candidates"])
        return output / "candidates.jsonl"

    rows, usage, ids = [], Counter(), set()
    for manifest in manifests:
        receipt = read_json(manifest)
        raw = manifest.with_name("candidates.jsonl")
        verify_file(raw, receipt["candidates"])
        usage.update(receipt["new_usage"])
        for row in records(raw):
            if row["id"] in ids:
                raise ValueError(f"duplicate candidate in supplemental collection: {row['id']}")
            ids.add(row["id"])
            rows.append(row)
    with report_directory(output) as staged:
        write_rows(staged / "candidates.jsonl", rows)
        write_json(staged / "manifest.json", {"collections": binding, "rows": len(rows),
                   "counts": dict(Counter(row["split"] for row in rows)), "new_usage": dict(usage),
                   "external_api_calls": 0, "candidates": file_info(staged / "candidates.jsonl")})
    return output / "candidates.jsonl"


def plan_supplement(work, number):
    previous = admission_dir(work, number - 1) / "selection-status.json"
    status = read_json(previous)
    destination = supplement_dir(work, number) / "plan.json"
    binding = reference(previous)
    if destination.exists():
        if read_json(destination)["selection"] != binding:
            raise ValueError("supplement plan is bound to another quota report")
        return

    topics = {split: dict(zip(QUOTAS[split], groups, strict=True))
              for split, groups in SUPPLEMENT_TOPICS.items()}
    angles = ("不同人物、地点和具体动作", "不同对象或限制条件", "鲜少覆盖的实际场景",
              "同一主题中不同的稳定事实", "从具体用途或例外切入")
    batches = []
    for split, missing in status["unfilled"].items():
        for cell, deficit in missing.items():
            category, turns = cell.rsplit("|", 1)
            observed = status["strata"][split][cell]
            rate = observed["selected"] / observed["candidates"] if observed["candidates"] else .5
            # Include headroom for model rejections and further deduplication.
            count = UNIT_SIZE * math.ceil(1.2 * deficit / max(.15, rate) / UNIT_SIZE)
            choices = topics[split][category]
            for offset in range(0, count, 100):
                serial = len(batches) + 1
                topic = choices[(number + serial) % len(choices)]
                angle = angles[(number + serial) % len(angles)]
                batches.append({"id": f"supp-{number:03}-{split}-{serial:04}", "split": split,
                                "topic_category": category, "multiturn": turns == "multi",
                                "topic": f"{topic}，补充角度：{angle}", "count": min(100, count - offset),
                                "seed_offset": number * 100_000_000})
    if not batches:
        raise ValueError("no open corpus quota to supplement")
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, {"selection": binding, "batches": batches})
    print({"round": number, "planned_candidates": sum(batch["count"] for batch in batches)}, flush=True)


def publish(work, raw, rows, decisions, semantic, frozen, *, sources, calibration):
    history = historical_admission_tasks()
    lexical = check_overlap(rows, history)
    selected, missing = pick(rows, decisions, lexical, semantic)
    audit = {"source_manifest": file_info(raw.parent / "manifest.json"),
             "review_profiles": [reference(source / "review/profile.json") for source in sources],
             "semantic_audit": file_info(work / "semantic-screen.json"),
             "semantic_pair_review": file_info(work / "semantic-review.json"),
             "human_review": "PENDING", "review_method": "distinct model judgment with archived evidence",
             "candidate_count": len(rows), "reviewed": len(decisions),
             "independent_pass": sum(row["accept"] for row in decisions.values()),
             "prefreeze_lexical_flags": len(lexical), "selected": len(selected), "unfilled": missing,
             "strata": {split: {} for split in QUOTAS}}
    for row in rows:
        turns = "multi" if len(row["messages"]) > 2 else "single"
        cell = f"{row['topic_category']}|{turns}"
        count = audit["strata"][row["split"]].setdefault(cell, {"candidates": 0, "selected": 0})
        count["candidates"] += 1
        count["selected"] += row["id"] in selected
    for split, cells in missing.items():
        for cell in cells:
            audit["strata"][split].setdefault(cell, {"candidates": 0, "selected": 0})
    write_json(work / "selection-status.json", audit)
    if any(missing.values()):
        print(f"Open corpus quotas remain; see {work / 'selection-status.json'}", flush=True)
        return False
    evidence = "independent-model review receipt and lexical/BGE audit in the campaign"
    reviews = []
    for row in rows:
        rid = row["id"]
        if rid not in decisions:
            continue
        review = decisions[rid]
        if rid in selected:
            status = "PASS"
        else:
            status = "PENDING" if review["accept"] else "FAIL"
        reviews.append({"id": rid, "message_sha256": row["message_sha256"], "status": status,
                        "origin": "independent_model", "reviewer": REVIEWER,
                        "evidence": {"scope": evidence, "reason": review["reason"], "artifact": review["artifact"]},
                        "checks": {check: "PASS" for check in CHECKS} if status == "PASS" else {},
                        **{k: review[k] for k in FAMILIES}})
    path = work / "review-for-freeze.jsonl"
    if path.exists():
        if list(records(path)) != reviews:
            raise ValueError("immutable admission reviews changed")
    else:
        write_rows(path, reviews)
    settings = read_json(CONFIG)
    tokenizer, _, _ = base_assets(settings)
    evidence_paths = [calibration, work / "semantic-screen.json", work / "semantic-review.json"]
    evidence_paths += [path for source in sources for path in sorted((source / "review").glob("*.json"))]
    evidence_paths += sorted((work / "similarity-review").glob("*.json"))
    freeze(raw, path, frozen, tokenizer, settings["max_seq_len"], inspected=audit,
           batch_manifests=[path for source in sources for path in collection_manifests(source)],
           review_evidence=evidence_paths)
    write_json(work / "freeze-audit.json", audit)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--reviewer", type=Path, required=True)
    parser.add_argument("--embedding", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18145)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--round", type=int, default=0, help="zero for initial collection, positive for supplements")
    parser.add_argument("--stage", choices=("calibrate", "collect", "review", "semantic", "semantic-review",
                                           "freeze", "plan-supplement"), required=True)
    args = parser.parse_args()
    if args.round < 0 or (args.stage == "plan-supplement" and not args.round):
        parser.error("supplement rounds start at one")
    if args.stage == "calibrate":
        calibrate_reviewer(args.previous, args.work, args.port, args.concurrency, args.reviewer)
        return
    if args.stage == "plan-supplement":
        plan_supplement(args.work, args.round)
        return
    source = supplement_dir(args.work, args.round) if args.round else args.work
    raw = collect(source / "generation", args.previous, source, supplemental=bool(args.round))
    if args.stage == "collect":
        return
    calibration_path = args.work / "review-calibration/result.json"
    if args.stage == "review":
        rows = sorted(records(raw), key=lambda row: row["id"])
        historical_hits = {b for _, b in check_overlap(rows, historical_admission_tasks(), historical_only=True)}
        rows = [row for row in rows if row["id"] not in historical_hits]
        calibration = read_json(calibration_path)
        if (calibration["status"] != "READY" or calibration["weights"] != file_info(args.reviewer)
                or calibration["system_sha256"] != identity([REVIEW_SYSTEM, GROUNDING_SYSTEM])):
            raise ValueError("independent review requires calibrated model and prompt")
        independent_review(rows, source / "review", args.port, args.concurrency, args.reviewer)
        return
    sources = [args.work, *(supplement_dir(args.work, n) for n in range(1, args.round + 1))]
    work = admission_dir(args.work, args.round)
    if args.round:
        raw = combined_collection(work, sources)
    rows = sorted(records(raw), key=lambda row: row["id"])
    if args.stage in ("semantic", "semantic-review"):
        history = historical_admission_tasks()
        if args.stage == "semantic":
            semantic_screen(rows, history, args.embedding, work / "semantic-screen.json")
        else:
            resolve_similarity(work, rows, history, read_json(work / "semantic-screen.json"),
                               args.port, args.concurrency)
        return
    reviews = {}
    for source in sources:
        for path in sorted((source / "review").glob("[0-9][0-9][0-9][0-9][0-9].json")):
            for row in read_json(path)["decisions"]:
                candidate = row["candidate"]
                if candidate in reviews:
                    raise ValueError(f"duplicate independent review for {candidate}")
                reviews[candidate] = {**row, "artifact": str(path.resolve())}
    settings = read_json(CONFIG)
    semantic = read_json(work / "semantic-screen.json")
    semantic["resolved_exclusions"] = read_json(work / "semantic-review.json")["unresolved_or_duplicate"]
    if not publish(work, raw, rows, reviews, semantic, ROOT / settings["dataset"],
                   sources=sources, calibration=calibration_path):
        raise SystemExit(42)


if __name__ == "__main__":
    main()
