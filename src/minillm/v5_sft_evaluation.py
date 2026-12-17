"""Paired continuation, chat, and recognition evaluations for PR #22."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import math
from pathlib import Path
import re

import torch

from .assessment_io import environment, publish_manifest, read_json, records, report_directory
from .checkpoint import load_training_state
from .corpus_utils import file_info, identity, verify_file
from .evaluation import EvaluationConfig, load_evaluation_model, repetition
from .evaluation_candidates import _rank, _score_tail
from .evaluation_scoring import score_answer
from .evaluation_windows import evaluate_indexed_windows
from .generate import stop_ids_for, truncate_at_stop
from .language_generation_analysis import STRATEGIES
from .language_generation_analysis import SEEDS, batch_generations
from .language_scaling_evaluation import DECODE
from .quantization_provenance import verify_quantized_tensors
from .quantize import BUDGET_BYTES, save_quantized
from .tokenizer import ASSISTANT_ID, END_OF_TURN_ID, EOS_ID, SYSTEM_ID, USER_ID
from .train import DIAGNOSTIC_ONLY, evaluate
from .training_manifest import dataset_identity, implementation_identity, write_json
from .training_milestones import require_identical_weights, verify_milestone, verify_model_metadata
from .v5_language_evaluation import _all_windows, _generation_metrics
from .v5_language_training import DATASET as PRETRAIN_DATASET, EVALUATION_CONFIG
from .v5_sft_data import (BENCHMARK, CHECKS, CONFIG, ROOT, StrictChatDataset, check_overlap,
                          frozen_manifest, historical_admission_tasks, historical_tasks, normalized,
                          validate_messages, verify_review_evidence, write_rows)
from .v5_sft_provenance import reference, verified_path

KNOWLEDGE = ROOT / "configs/v5-sft-knowledge-probes.json"
CHAT_DECODE = (("greedy", 42), *(("standard_sampling", seed) for seed in SEEDS))
BUDGET = 96
TEST_NODES = ("base20m", "best_fp32", "best_int4")
RUBRIC = ("relevance", "fluency", "completeness", "fact_accuracy", "instruction_following", "context_understanding")


def answer_index(rows, width=12):
    index = defaultdict(set)
    for row in rows:
        for turn in row["messages"]:
            if turn["role"] != "assistant":
                continue
            text = normalized(turn["content"])
            for i in range(len(text) - width + 1):
                index[text[i:i+width]].add((row["id"], text))
    return index


def match_answer(text, index, width=12):
    query = normalized(text)
    best = (0, "")
    for i in range(len(query) - width + 1):
        prefix = query[i:i+width]
        for row_id, answer in index.get(prefix, ()):
            j = answer.find(prefix)
            while j != -1:
                n = width
                while i + n < len(query) and j + n < len(answer) and query[i+n] == answer[j+n]:
                    n += 1
                best = max(best, (n, row_id))
                j = answer.find(prefix, j + 1)
    return {"matched_chars": best[0], "train_id": best[1] or None}


def _generate(model, tokenizer, ids, strategy, generator, *, raw=False, budget=BUDGET):
    stops = stop_ids_for(raw)
    device = next(model.parameters()).device
    inputs = torch.tensor([ids], device=device)
    generated = model.generate(inputs, max_new_tokens=budget, generator=generator,
                               stop_token_ids=stops, eos_token_id=model.cfg.eos_token_id,
                               **STRATEGIES[strategy])[0, len(ids):].tolist()
    kept = truncate_at_stop(generated, stops)
    text = tokenizer.decode(kept)
    return {"text": text, "generated_ids": generated, "ended": bool(generated and generated[-1] in stops),
            "eos": bool(generated and generated[-1] == EOS_ID),
            "end_of_turn": bool(generated and generated[-1] == END_OF_TURN_ID),
            "role_confusion": bool(set(kept).intersection((SYSTEM_ID, USER_ID, ASSISTANT_ID))
                                   or re.search(r"(?m)^\s*(用户|助手|系统|user|assistant|system)\s*[:：]", text)),
            **repetition(text, kept)}


@torch.inference_mode()
def chat_predictions(model, tokenizer, rows, protocols, index=None, *, generated_history=False):
    model.eval()
    for strategy, seed in protocols:
        generator = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
        for row in rows:
            chat = row["messages"]
            history = list(chat)
            for turn in range(1, len(chat), 2):
                prompt = history[:turn]
                ids = tokenizer.apply_chat_template(prompt, add_generation_prompt=True)
                result = _generate(model, tokenizer, ids, strategy, generator)
                reference = chat[turn]["content"]
                if generated_history:
                    history[turn] = {"role": "assistant", "content": result["text"]}
                yield {"id": row["id"], "category": row["topic_category"], "turn": turn // 2 + 1,
                       "prompt": prompt, "reference": reference,
                       "context": "generated" if generated_history else "reference", "strategy": strategy, "seed": seed, **result,
                       "exact_surface_match": result["text"].strip() == reference,
                       "normalized_match": normalized(result["text"]) == normalized(reference),
                       "training_overlap": match_answer(result["text"], index) if index is not None else None,
                       "human_review": {"status": "PENDING", "criteria": RUBRIC}}


def chat_summary(predictions):
    groups = defaultdict(list)
    for row in predictions:
        key = (row["strategy"], row["seed"])
        for condition in ("all", row["category"], "context_turn" if row["turn"] > 1 else "initial_turn"):
            groups[(*key, condition)].append(row)
    metrics = ("ended", "eos", "end_of_turn", "role_confusion", "normalized_match", "exact_surface_match",
               "token_4gram_repeat_ratio", "character_3gram_repeat_ratio")
    return [{"strategy": key[0], "seed": key[1], "subset": key[2], "outputs": len(rows),
             **{name: sum(row[name] for row in rows) / len(rows) for name in metrics},
             "train_overlap_12_chars": (sum(r["training_overlap"]["matched_chars"] >= 12 for r in rows) / len(rows)
                                       if rows[0]["training_overlap"] is not None else None),
             "human_review": "PENDING"} for key, rows in groups.items()]


def _receipt(directory, binding):
    manifest = read_json(directory / "manifest.json")
    if manifest["binding"] != binding:
        raise ValueError(f"{directory}: immutable report binding differs")
    for name, info in manifest["files"].items():
        if name != Path(name).name:
            raise ValueError("invalid report file name")
        verify_file(directory / name, info)
    return manifest


def diagnostic_binding(tokenizer, picked, report, out, frozen, base_info, dataset, updates):
    state = load_training_state(out / "state.pt", mmap=True)
    manifest = read_json(out / "training-manifest.json")
    final = torch.load(out / "model.pt", map_location="cpu", mmap=True, weights_only=True)
    effective, _ = dataset_identity(dataset, tokenizer.ignore_index)
    if (state["manifest"] != manifest or state["global_step"] != updates
            or manifest["training"]["target_optimizer_updates"] != updates
            or manifest["provenance"]["base"] != base_info
            or manifest["provenance"]["frozen_dataset_content_id"] != frozen["content_id"]
            or any(manifest["dataset"][split] != effective for split in ("train", "val"))
            or final.get("scope") != DIAGNOSTIC_ONLY or final.get("experiment") != "overfit32"
            or final.get("dataset_content_id") != frozen["content_id"]):
        raise ValueError("diagnostic training state, base or selected samples differ")
    verify_model_metadata(final, state, context="diagnostic model")
    require_identical_weights(state["model"], final["model"], "diagnostic final")
    if not all(bool(torch.isfinite(value).all()) for value in final["model"].values()):
        raise ValueError("diagnostic final weights contain NaN/Inf")
    log = list(records(out / "training-log.jsonl"))
    steps = [row for row in log if row["event"] == "train"]
    curve = [row for row in log if row["event"] == "validation"]
    if ([row["global_step"] for row in steps] != list(range(1, updates + 1))
            or [row["global_step"] for row in curve] != list(range(20, updates + 1, 20))
            or [dict(step=row["global_step"], mode="sft",
                     **{k: v for k, v in row.items() if k not in ("event", "global_step")})
                for row in curve] != state["history"]):
        raise ValueError("diagnostic raw learning curve or actual update count differs")
    failures = report / "diagnostic-numerical-errors.jsonl"
    errors = list(records(failures)) if failures.exists() else []
    nonfinite = len(errors) + sum(
        not math.isfinite(row[field]) for row in steps for field in ("loss", "gradient_norm", "learning_rate")
    ) + sum(not math.isfinite(row["loss"]) for row in curve)
    binding = {"checkpoint": file_info(out / "model.pt"), "dataset_content_id": frozen["content_id"],
               "updates": state["global_step"], "base_sha256": base_info["checkpoint"]["sha256"],
               "samples": [{"id": row["id"], "message_sha256": identity(row["messages"])} for row in picked],
               "training_manifest": file_info(out / "training-manifest.json"),
               "training_log": file_info(out / "training-log.jsonl"),
               "numerical_errors": file_info(failures) if failures.exists() else None}
    return binding, curve, nonfinite


def diagnostic_metrics(predictions, picked, tokenizer, curve, nonfinite):
    if len(picked) != 32 or [p["id"] for p in predictions] != [row["id"] for row in picked]:
        raise ValueError("diagnostic greedy generation must cover the fixed 32 samples in order")
    exact = ended = roles = 0
    stops = stop_ids_for(False)
    for item, row in zip(predictions, picked, strict=True):
        prompt = row["messages"][:1]
        reference_answer = row["messages"][1]["content"]
        raw = item["generated_ids"]
        if (item["prompt"] != prompt or item["reference"] != reference_answer
                or (item["strategy"], item["seed"], item["turn"]) != ("greedy", 42, 1)
                or not isinstance(raw, list) or len(raw) > BUDGET
                or any(type(token) is not int or not 0 <= token < tokenizer.vocab_size for token in raw)
                or any(token in stops for token in raw[:-1])):
            raise ValueError("diagnostic prediction record does not match its prompt or generation protocol")
        kept = truncate_at_stop(raw, stops)
        text = tokenizer.decode(kept)
        if item["text"] != text:
            raise ValueError("diagnostic text differs from raw generated token IDs")
        exact += text.strip() == reference_answer
        ended += bool(raw and raw[-1] == END_OF_TURN_ID)
        roles += bool(set(kept) & {SYSTEM_ID, USER_ID, ASSISTANT_ID} or
                      re.search(r"(?m)^\s*(用户|助手|系统|user|assistant|system)\s*[:：]", text))
    loss = curve[-1]["loss"]
    failures = []
    if not 0 <= loss <= .1:
        failures.append(f"Assistant Loss {loss} exceeds 0.1 or is invalid")
    if exact < 29:
        failures.append(f"Greedy exact match {exact}/32 is below 29/32")
    if ended < 29:
        failures.append(f"Chat END_OF_TURN {ended}/32 is below 29/32")
    if nonfinite or roles:
        failures.append(f"NaN/Inf events={nonfinite}, role boundary errors={roles}")
    return {"assistant_loss": loss, "greedy_exact": exact, "normal_end": ended,
            "role_errors": roles, "nonfinite": nonfinite, "failures": failures,
            "status": "FAIL" if failures else "PASS"}


def verify_diagnostic(target, picked, tokenizer, binding, curve, nonfinite):
    manifest = _receipt(target, binding)
    if not {"predictions.jsonl", "result.json"} <= manifest["files"].keys():
        raise ValueError("diagnostic report is incomplete")
    predictions = list(records(target / "predictions.jsonl"))
    metrics = diagnostic_metrics(predictions, picked, tokenizer, curve, nonfinite)
    if metrics["failures"]:
        raise ValueError("formal diagnostic failed: " + "; ".join(metrics["failures"]))
    result = read_json(target / "result.json")
    if (result.get("gate") != metrics or result.get("learning_curve") != curve
            or result.get("generation") != chat_summary(predictions)
            or result.get("base") != read_json(target.parent / "diagnostic-base-loss.json")):
        raise ValueError("formal diagnostic failed: result.json differs from replay")
    return manifest


def diagnostic_result(model, tokenizer, picked, report, binding, curve, nonfinite):
    target = report / "diagnostic-result"
    if not target.exists():
        predictions = list(chat_predictions(model, tokenizer, picked, CHAT_DECODE[:1]))
        with report_directory(target) as directory:
            write_rows(directory / "predictions.jsonl", predictions)
            write_json(directory / "result.json", {"base": read_json(report / "diagnostic-base-loss.json"),
                       "gate": diagnostic_metrics(predictions, picked, tokenizer, curve, nonfinite),
                       "generation": chat_summary(predictions), "learning_curve": curve})
            publish_manifest(directory, "manifest.json", {"binding": binding})
    verify_diagnostic(target, picked, tokenizer, binding, curve, nonfinite)


def knowledge_specs(world):
    probes = read_json(KNOWLEDGE)
    if [row["id"] for row in probes] != [row["id"] for row in world]:
        raise ValueError("knowledge probes do not cover the frozen 97 questions")
    for row, task in zip(probes, world, strict=True):
        if (row["answer"] != task["reference"] or not row["cloze"].endswith("：")
                or row["answer"] in row["cloze"]
                or len({row["answer"], *row["distractors"]}) != len(row["distractors"]) + 1):
            raise ValueError(f"{task['id']}: malformed or leaking candidate probe")
        yield row, task


@torch.inference_mode()
def knowledge_predictions(model, tokenizer, specs):
    generator = torch.Generator(device=next(model.parameters()).device).manual_seed(42)
    for probe, task in specs:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": task["prompt"]}], add_generation_prompt=True)
        cloze = tokenizer.encode(probe["cloze"], category="zh")
        options = sorted([probe["answer"], *probe["distractors"]])
        rankings = {}
        # Each option is scored in isolation, so its position cannot affect the prompt.
        for condition, prefix in (("chat", prompt), ("cloze", cloze)):
            likelihoods = {}
            for option in options:
                tail = tokenizer.encode(option, category="zh")
                likelihoods[option] = _score_tail(model, prefix + tail, len(prefix), "mean")
                likelihoods[option]["conditional_probability"] = math.exp(-likelihoods[option]["negative_log_likelihood"])
            if len({tuple(row["token_ids"]) for row in likelihoods.values()}) != len(likelihoods):
                raise ValueError(f"{task['id']}: choices collapse under the tokenizer")
            rankings[condition] = _rank(likelihoods, probe["answer"])
        free_chat = _generate(model, tokenizer, prompt, "greedy", generator)
        blank = _generate(model, tokenizer, cloze, "greedy", generator, raw=True, budget=32)
        yield {"id": task["id"], "rankings": rankings, "cloze": probe["cloze"],
               "free_chat": free_chat, "free_chat_score": score_answer(free_chat["text"], task),
               "free_cloze": blank, "free_cloze_score": score_answer(blank["text"], task),
               "reference": probe["answer"], "chance": 1 / len(options), "independent_review": "PENDING"}


def knowledge_summary(knowledge):
    return {"total": len(knowledge), "mean_chance": sum(r["chance"] for r in knowledge) / len(knowledge),
            "free_chat_correct": sum(r["free_chat_score"]["correct"] for r in knowledge),
            "free_cloze_correct": sum(r["free_cloze_score"]["correct"] for r in knowledge),
            "choice_correct": {k: sum(r["rankings"][k]["score"]["correct"] for r in knowledge)
                               for k in ("chat", "cloze")}}


def baseline_knowledge(base, target, device):
    tokenizer, checkpoint, evidence = base
    probes = list(knowledge_specs(historical_tasks()[1]))
    binding = {"base": evidence, "probes": file_info(KNOWLEDGE), "history": file_info(ROOT / BENCHMARK),
               "environment": environment(device), "implementation": file_info(Path(__file__))}
    if target.exists():
        _receipt(target, binding)
        return
    model, _ = load_evaluation_model(checkpoint, tokenizer, device)
    with report_directory(target) as directory:
        predictions = list(knowledge_predictions(model, tokenizer, probes))
        write_rows(directory / "historical-knowledge.jsonl", predictions)
        write_json(directory / "result.json", knowledge_summary(predictions))
        publish_manifest(directory, "manifest.json", {"binding": binding})


def generalization_rows(path, train, heldout, historical):
    """Validate independent model/human review and the declared relationship to training."""
    if path is None:
        raise ValueError("independently frozen generalization data is required")
    by_id = {row["id"]: row for row in train}
    taken = by_id.keys() | {row["id"] for row in heldout}
    train_facts = {normalized(row["fact_family"]) for row in train}
    train_expressions = {normalized(row["question_family"]) for row in train}
    cases = list(records(path))
    seen = set()
    for row in cases:
        review = row["review"]
        if (row["id"] in taken or row["id"] in seen or not review["reviewer"] or not review["evidence"]
                or review["origin"] not in ("human", "independent_model")
                or any(review["checks"].get(key) != "PASS" for key in CHECKS)
                or not isinstance(row.get("source"), dict) or not row["source"].get("model")
                or not row["source"].get("evidence") or row["source"]["model"] == review["reviewer"]
                or review.get("message_sha256") != identity(row["messages"])
                or any(review["checks"].get(k) != "PASS" for k in ("family_membership", "anchor_relationship"))
                or any(not normalized(row[key]) for key in ("fact_family", "question_family"))):
            raise ValueError("generalization review or identity is incomplete")
        validate_messages(row["messages"])
        kind = row["topic_category"]
        anchor = by_id.get(row.get("anchor_id"))
        fact, question = (normalized(row[k]) for k in ("fact_family", "question_family"))
        if anchor and row.get("anchor_message_sha256") != identity(anchor["messages"]):
            raise ValueError("generalization anchor message hash differs")
        if kind == "fact_generalization":
            valid = anchor and fact == normalized(anchor["fact_family"]) and question not in train_expressions
        elif kind == "expression_generalization":
            valid = anchor and question == normalized(anchor["question_family"]) and fact not in train_facts
        else:
            valid = kind == "unseen_knowledge" and not row.get("anchor_id") and fact not in train_facts and question not in train_expressions
        if not valid:
            raise ValueError("generalization subtype and frozen family membership disagree")
        seen.add(row["id"])
    if (Counter(r["topic_category"] for r in cases) != GENERALIZATION_QUOTAS
            or check_overlap((*train, *heldout, *cases), historical)):
        raise ValueError("generalization population is incomplete or has lexical overlap")
    return cases


GENERALIZATION_QUOTAS = {"fact_generalization": 100, "expression_generalization": 100, "unseen_knowledge": 100}


def freeze_generalization(source, output, dataset, frozen, evidence):
    if not evidence:
        raise ValueError("archived generalization review evidence is required")
    train, val, test = (list(records(dataset / f"{split}.jsonl")) for split in ("train", "val", "test"))
    cases = generalization_rows(source, train, (*val, *test), historical_admission_tasks())
    review_refs = [reference(path) for path in sorted(evidence)]
    verify_review_evidence([{**row["review"], "id": row["id"]} for row in cases], review_refs)
    with report_directory(output) as directory:
        write_rows(directory / "cases.jsonl", cases)
        binding = {"dataset_content_id": frozen["content_id"], "original": reference(source),
                   "review_evidence": review_refs,
                   "coverage": GENERALIZATION_QUOTAS, "unseen_definition": "unseen in SFT Train"}
        publish_manifest(directory, "manifest.json", {"binding": binding})


def frozen_generalization(directory, dataset, frozen):
    binding = read_json(directory / "manifest.json")["binding"]
    manifest = _receipt(directory, binding)
    if (binding["dataset_content_id"] != frozen["content_id"] or not binding["review_evidence"]
            or binding["coverage"] != GENERALIZATION_QUOTAS or "cases.jsonl" not in manifest["files"]):
        raise ValueError("incomplete generalization freeze or frozen corpus identity differs")
    train, val, test = (list(records(dataset / f"{split}.jsonl")) for split in ("train", "val", "test"))
    cases = generalization_rows(directory / "cases.jsonl", train, (*val, *test), historical_admission_tasks())
    verify_review_evidence([{**row["review"], "id": row["id"]} for row in cases], binding["review_evidence"])
    if cases != list(records(verified_path(binding["original"]))):
        raise ValueError("frozen generalization rows differ from original source")
    return cases


def quantized_best(best, tokenizer, directory):
    binding = {"source": file_info(best), "bits": 4, "group_size": 128,
               "implementation": {name: file_info(ROOT / "src/minillm" / name)
                                  for name in ("quantize.py", "quantization_provenance.py")}}
    model, metadata = load_evaluation_model(best, tokenizer, torch.device("cpu"))
    target = directory / "model-int4.pt"
    if directory.exists():
        _receipt(directory, binding)
    else:
        with report_directory(directory) as staged:
            save_quantized(staged / target.name, model, 4, 128,
                           tokenizer_fingerprint=tokenizer.fingerprint, metadata=metadata)
            if (staged / target.name).stat().st_size > BUDGET_BYTES:
                raise ValueError("INT4 exceeds 50,000,000 bytes")
            publish_manifest(staged, "manifest.json", {"binding": binding})
    if target.stat().st_size > BUDGET_BYTES:
        raise ValueError("INT4 exceeds 50,000,000 bytes")
    compressed = torch.load(target, map_location="cpu", weights_only=True, mmap=True)
    if (any(compressed.get(key) != metadata[key] for key in ("architecture", "arch_version", "config", "mode",
                                                            "step", "tokens_seen", "tokenizer_fingerprint"))
            or compressed.get("quantized_bits") != 4):
        raise ValueError("INT4 checkpoint metadata does not match best FP32 source")
    verify_quantized_tensors(compressed, model)
    return target


def test_receipt(lock_path, expected, name, target, *, nodes=TEST_NODES, required=None):
    """Check the whole lock and its live inputs before generation or cache reuse."""
    if name not in nodes:
        raise ValueError(f"{name}: only Base, selected FP32 and matching INT4 may run Test")
    if not lock_path.is_file() or read_json(lock_path) != expected:
        raise ValueError("Test requires the complete immutable Validation-based protocol lock")
    if tuple(expected["test_nodes"]) != nodes:
        raise ValueError("Test population differs from the locked protocol")
    for ref in expected["inputs"].values():
        verified_path(ref)
    binding = {"lock": file_info(lock_path), "node": name}
    if target.exists():
        receipt = _receipt(target, binding)
        if not (required or {"result.json", "chat-test.jsonl", "chat-test-generated.jsonl"}) <= receipt["files"].keys():
            raise ValueError("cached Test report is incomplete")
    return binding


def chat_evaluation(model, tokenizer, rows, index, directory, split):
    reference = list(chat_predictions(model, tokenizer, rows, CHAT_DECODE, index))
    actual = list(chat_predictions(model, tokenizer, [row for row in rows if len(row["messages"]) > 2],
                                   CHAT_DECODE, index, generated_history=True))
    write_rows(directory / f"chat-{split}.jsonl", reference)
    write_rows(directory / f"chat-{split}-generated.jsonl", actual)
    return {"reference_history": chat_summary(reference),
            "generated_history": chat_summary([row for row in actual if row["turn"] > 1])}


def evaluate_experiment(settings, base, report, generalization):
    from .v5_sft_experiment import DEVICE, _write_or_verify

    tokenizer, checkpoint, base_info = base
    dataset = ROOT / settings["dataset"]
    frozen = frozen_manifest(dataset, tokenizer, settings["max_seq_len"])
    general = frozen_generalization(generalization, dataset, frozen)
    out = ROOT / settings["out"] / "formal"
    state = load_training_state(out / "state.pt", mmap=True)
    manifest = state["manifest"]
    step_size = manifest["training"]["optimizer_updates_per_epoch"]
    epoch_steps = [step_size * n for n in range(1, settings["epochs"] + 1)]
    best_status = read_json(out / "best-checkpoint-status.json")
    best = best_status["checkpoint"]
    if (manifest != read_json(out / "training-manifest.json")
            or manifest["provenance"]["base"] != base_info
            or manifest["provenance"]["generalization"] != file_info(generalization / "manifest.json")
            or manifest["provenance"]["frozen_dataset"] != file_info(dataset / "manifest.json")
            or state["global_step"] != epoch_steps[-1] or [row["step"] for row in state["history"]] != epoch_steps
            or best_status["status"] != "AVAILABLE" or best["step"] != min(state["history"], key=lambda r: r["loss"])["step"]
            or best["val_loss"] != state["best_loss"]):
        raise ValueError("formal run has no complete validation-based selection")
    verify_file(out / "best.pt", best["file"])
    verify_file(report / "diagnostic-result" / "manifest.json", manifest["provenance"]["diagnostic"])
    verify_milestone(out / "milestones" / "step-0", manifest, step=0, tokens=0)
    nodes = {"base20m": checkpoint}
    for i, step in enumerate(epoch_steps, 1):
        node = out / "milestones" / f"step-{step}"
        verify_milestone(node, manifest, step=step, tokens=frozen["identity"]["statistics"]["train"]["assistant_tokens"] * i)
        nodes[f"epoch{i}"] = node / "model.pt"
    best_model = torch.load(out / "best.pt", map_location="cpu", weights_only=True, mmap=True)
    best_epoch = torch.load(nodes[f"epoch{epoch_steps.index(best['step']) + 1}"], map_location="cpu",
                            weights_only=True, mmap=True)
    verify_model_metadata(best_model, {**state, "global_step": best["step"], "tokens_seen": best["tokens_seen"]},
                          context="selected checkpoint")
    require_identical_weights(best_epoch["model"], best_model["model"], "validation best")
    del best_model, best_epoch, state
    nodes["best_fp32"] = out / "best.pt"
    nodes["best_int4"] = quantized_best(out / "best.pt", tokenizer, report / "int4")
    raw_config = EvaluationConfig(**read_json(EVALUATION_CONFIG))
    validation_windows = _all_windows(PRETRAIN_DATASET / "val.bin", raw_config)
    tasks, world = historical_tasks()
    raw_tasks = [{**row, "generation_mode": "raw"} for row in tasks]
    probes = list(knowledge_specs(world))
    inputs = {name: reference(path) for name, path in {
        **nodes, "training_manifest": out / "training-manifest.json",
        "training_state": out / "state.pt", "best_status": out / "best-checkpoint-status.json",
        "dataset": dataset / "manifest.json", "val_data": dataset / "val.jsonl",
        "test_data": dataset / "test.jsonl", "train_data": dataset / "train.jsonl",
        "history": ROOT / BENCHMARK, "knowledge_probes": KNOWLEDGE, "raw_config": EVALUATION_CONFIG,
        "generalization": generalization / "manifest.json",
        "generalization_rows": generalization / "cases.jsonl",
        "int4_provenance": report / "int4" / "manifest.json",
        "pretrain_val_bin": PRETRAIN_DATASET / "val.bin",
        "pretrain_val_index": PRETRAIN_DATASET / "val.token-index.jsonl",
        "diagnosis": report / "diagnostic-result" / "manifest.json",
    }.items()}
    protocol = {"selection": best, "inputs": inputs, "pretrain_val": validation_windows[2],
                "chat_protocol": [list(pair) for pair in CHAT_DECODE], "chat_budget": BUDGET,
                "chat_strategies": {name: STRATEGIES[name] for name, _ in CHAT_DECODE},
                "scoring": {"rubric": list(RUBRIC), "replay_min_chars": 12,
                            "recognition": "mean conditional token log probability",
                            "selection": "minimum assistant Validation loss, earliest tie"},
                "environment": environment(DEVICE),
                "implementation": implementation_identity(CONFIG, ROOT / "scripts/run_v5_language_sft_5k.py",
                                                          ROOT / "scripts/evaluate_v5_sft_unseen.py")}
    train, val = (list(records(dataset / f"{split}.jsonl")) for split in ("train", "val"))
    val_data = StrictChatDataset(dataset / "val.jsonl", tokenizer, settings["max_seq_len"], rows=val)
    index = answer_index(train)
    general_data = StrictChatDataset(generalization / "cases.jsonl", tokenizer, settings["max_seq_len"], rows=general)
    results = {}
    for name, path in nodes.items():
        target = report / "evaluation" / name
        binding = {"protocol": identity(protocol), "node": name}
        if target.exists():
            _receipt(target, binding)
        else:
            model, _ = load_evaluation_model(path, tokenizer, DEVICE)
            with report_directory(target) as directory:
                losses = {split: evaluate(model, data, DEVICE, batch_size=1,
                                          pad_token_id=model.cfg.pad_token_id, ignore_index=model.cfg.ignore_index)
                          for split, data in (("val", val_data), ("generalization", general_data))}
                losses["original_v5_val"] = evaluate_indexed_windows(model, *validation_windows,
                                                                     DEVICE, raw_config.batch_size)
                chat_results = {split: chat_evaluation(model, tokenizer, population, index, directory, split)
                                for split, population in (("val", val), ("generalization", general))}
                raw_results = []
                with (directory / "historical-continuation.jsonl").open("x", encoding="utf-8") as handle:
                    from .language_diagnostics import _record_predictions
                    for strategy in DECODE:
                        for seed in ((raw_config.seed,) if strategy == "greedy" else SEEDS):
                            decoded = batch_generations(model, tokenizer, raw_tasks, replace(raw_config, seed=seed),
                                                        STRATEGIES[strategy], 1.0, batch_size=24, scored=True)
                            meta = {"strategy": strategy, "seed": seed}
                            _record_predictions(handle, decoded, meta)
                            raw_results.append({**meta, **_generation_metrics(decoded),
                                                "ended": sum(row["stop_reason"] == "eos" for row in decoded)/len(decoded)})
                knowledge = list(knowledge_predictions(model, tokenizer, probes))
                write_rows(directory / "historical-knowledge.jsonl", knowledge)
                write_json(directory / "result.json", {"loss": losses, "raw": raw_results, "chat": chat_results,
                           "knowledge": knowledge_summary(knowledge)})
                publish_manifest(directory, "manifest.json", {"binding": binding})
            del model
        results[name] = read_json(target / "result.json")
    inputs = dict(inputs)
    for name in nodes:
        validation = report / "evaluation" / name / "manifest.json"
        inputs[f"validation_{name}"] = reference(validation)
    lock = {**protocol, "test_nodes": list(TEST_NODES), "inputs": inputs}
    lock_path = report / "test-unlock.json"
    _write_or_verify(lock_path, lock)
    test, test_data = None, None
    test_results, aligned = {}, {}
    for name in TEST_NODES:
        target = report / "test" / name
        binding = test_receipt(lock_path, lock, name, target)
        if test is None:
            test = list(records(dataset / "test.jsonl"))
            test_data = StrictChatDataset(dataset / "test.jsonl", tokenizer, settings["max_seq_len"], rows=test)
        if not target.exists():
            model, _ = load_evaluation_model(nodes[name], tokenizer, DEVICE)
            with report_directory(target) as directory:
                loss = evaluate(model, test_data, DEVICE, batch_size=1, pad_token_id=model.cfg.pad_token_id,
                                ignore_index=model.cfg.ignore_index)
                chat = chat_evaluation(model, tokenizer, test, index, directory, "test")
                write_json(directory / "result.json", {"loss": loss, "chat": chat})
                publish_manifest(directory, "manifest.json", {"binding": binding})
            del model
        test_results[name] = read_json(target / "result.json")
        aligned[name] = {r["id"]: r for r in records(target / "chat-test.jsonl")
                         if r["strategy"] == "greedy" and r["turn"] == 1}

    examples = []
    for category in sorted({row["topic_category"] for row in test}):
        examples.extend(sorted((row for row in test if row["topic_category"] == category),
                               key=lambda row: row["id"])[:6])
    comparison = [{"id": row["id"], "question": row["messages"][0]["content"],
                   "reference": row["messages"][1]["content"],
                   "responses": {name: entries[row["id"]]["text"] for name, entries in aligned.items()}}
                  for row in examples]
    _write_or_verify(report / "paired-test-examples.json", comparison)
    _write_or_verify(report / "results.json", {"validation_and_generalization": results, "test": test_results,
                     "human_language_scoring": "PENDING", "independent_knowledge_option_review": "PENDING",
                     "int4_bytes": nodes["best_int4"].stat().st_size})
