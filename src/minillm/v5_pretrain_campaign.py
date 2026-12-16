"""Stage snapshots, validation-only selection and common FP32/INT4 evaluation."""

import math
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import mean

import torch

from .assessment_io import publish_manifest, read_json, records, report_directory
from .corpus_utils import file_info, identity, verify_file
from .evaluation import EvaluationConfig, load_evaluation_model
from .evaluation_windows import evaluate_indexed_windows
from .language_diagnostics import _record_predictions
from .language_generation_analysis import SEEDS, STRATEGIES, batch_generations
from .language_scaling_evaluation import DECODE
from .train import save_model_checkpoint
from .v5_expansion import QA
from .v5_language_evaluation import _all_windows, _generation_metrics
from .v5_language_training import EVALUATION_CONFIG
from .v5_pretrain import CONFIG, DEVICE, OLD, batch, publish, train
from .v5_pretrain_release import dataset
from .v5_sft_data import historical_tasks, write_rows
from .v5_sft_evaluation import (
    _receipt,
    answer_index,
    chat_evaluation,
    knowledge_predictions,
    knowledge_specs,
    knowledge_summary,
    quantized_best,
)
from .v5_sft_experiment import base_assets


@torch.inference_mode()
def losses(model, corpus):
    _, data, plan, categories = corpus
    model.eval()
    sums, counts = Counter(), Counter()
    for start, n in plan:
        inputs = {k: v.to(DEVICE) for k, v in batch(data, (start, n)).items()}
        value = float(model(**inputs).loss_sum)
        if not math.isfinite(value):
            raise ValueError("invalid validation loss")
        for key in ("all", categories[start]):
            sums[key] += value
            counts[key] += n - 1
    return {
        k: dict(loss=v / counts[k], ppl=math.exp(v / counts[k]), tokens=counts[k])
        for k, v in sums.items()
    }


def execute():
    if (
        file_info(CONFIG)["sha256"]
        != "d288486bc8c58d10000498100e8048122706a95384b5fe6ae0f2830e9766400f"
    ):
        raise ValueError("unvalidated training profile")
    cfg = read_json(CONFIG)
    tok, base, ev = base_assets(cfg)
    out = Path(cfg["out"])
    diagnostic = out / "DIAGNOSTIC_ONLY"
    done = read_json(diagnostic / "complete.json")
    latest = read_json(diagnostic / "latest.json")
    verify_file(diagnostic / latest["name"], latest["file"])
    if (
        done["steps"] != 100
        or done["tokens"] != 818400
        or done["binding"]["config"] != file_info(CONFIG)
        or done["binding"]["base"] != ev
        or not done["binding"]["diagnostic"]
        or latest["step"] != 100
    ):
        raise ValueError("diagnostic not complete")
    root = Path(cfg["dataset"]) / "frozen"
    cid, data, plan, _ = dataset(root, "train", cfg, ev)
    val = dataset(root, "val", cfg, ev)
    if (
        val[0] != cid
        or sum(n - 1 for _, n in plan) != cfg["target_tokens"]
        or cfg["stage_tokens"] != 20000000
    ):
        raise ValueError("invalid frozen budget")

    def stage(i, model, history, state, binding):
        target = out / f"stage-{i}"
        receipt = dict(binding=binding, stage=i, step=len(history))
        if target.exists():
            _receipt(target, receipt)
            prior = torch.load(
                target / "model.pt", weights_only=True, map_location="cpu", mmap=True
            )
            if any(
                not torch.equal(t.cpu(), prior["model"][k])
                for k, t in model.state_dict().items()
            ):
                raise ValueError("replayed stage differs")
            return
        with report_directory(target) as tmp:
            result = losses(model, val)
            model.train()
            os.link(state, tmp / "state.pt")
            if i:
                save_model_checkpoint(
                    tmp / "model.pt",
                    model,
                    tok,
                    step=len(history),
                    tokens=history[-1]["tokens"] + 20001696,
                    val_loss=result["all"]["loss"],
                    extra={"mode": "pretrain"},
                )
            else:
                import shutil

                shutil.copyfile(base, tmp / "model.pt")
            publish(
                tmp / "validation.json",
                dict(
                    losses=result,
                    last=history[-1] if i else None,
                    elapsed=sum(r["seconds"] for r in history),
                    peak=max((r["peak_bytes"] for r in history), default=0),
                ),
            )
            publish_manifest(tmp, "manifest.json", {"binding": receipt})

    train(
        cfg,
        base,
        data,
        plan,
        out,
        dict(
            base=ev,
            content_id=cid,
            implementation=file_info(Path(__file__).with_name("v5_pretrain.py")),
        ),
        diagnostic=False,
        stage=stage,
    )


def knowledge_metrics(rows):
    result = knowledge_summary(rows)
    for kind in ("chat", "cloze"):
        gaps = []
        for r in rows:
            scores = r["rankings"][kind]["candidates"]
            gaps.append(
                scores[r["reference"]]["score"]
                - mean(v["score"] for k, v in scores.items() if k != r["reference"])
            )
        result[kind + "_mean_logp_gap"] = mean(gaps)
    return result


def evaluate_node(path, tok, target, corpus):
    config = EvaluationConfig(**read_json(EVALUATION_CONFIG))
    tasks, world = historical_tasks()
    inputs = {
        "val": QA / "frozen/val.jsonl",
        "generalization": QA / "generalization/cases.jsonl",
    }
    binding = dict(
        model=file_info(path),
        dataset=corpus[0],
        tasks=identity(tasks),
        config=file_info(EVALUATION_CONFIG),
        chat={k: file_info(p) for k, p in inputs.items()},
        implementation=file_info(Path(__file__)),
    )
    if target.exists():
        _receipt(target, binding)
        return read_json(target / "result.json")
    model, _ = load_evaluation_model(path, tok, DEVICE)
    with report_directory(target) as tmp:
        original = evaluate_indexed_windows(
            model, *_all_windows(OLD / "val.bin", config), DEVICE, config.batch_size
        )
        knowledge = list(
            knowledge_predictions(model, tok, list(knowledge_specs(world)))
        )
        write_rows(tmp / "knowledge.jsonl", knowledge)
        by_category = {
            k: knowledge_metrics(
                [r for r, t in zip(knowledge, world, strict=True) if t["category"] == k]
            )
            for k in sorted({t["category"] for t in world})
        }
        index = answer_index(list(records(QA / "frozen/train.jsonl")))
        chat = {
            k: chat_evaluation(model, tok, list(records(p)), index, tmp, k)
            for k, p in inputs.items()
        }
        raw = []
        with (tmp / "raw.jsonl").open("x", encoding="utf8") as handle:
            for strategy in DECODE:
                for seed in (config.seed,) if strategy == "greedy" else SEEDS:
                    rows = batch_generations(
                        model,
                        tok,
                        [dict(r, generation_mode="raw") for r in tasks],
                        replace(config, seed=seed),
                        STRATEGIES[strategy],
                        1.0,
                        batch_size=24,
                        scored=True,
                    )
                    meta = dict(strategy=strategy, seed=seed)
                    _record_predictions(handle, rows, meta)
                    raw.append(
                        dict(
                            **meta,
                            **_generation_metrics(rows),
                            length=mean(len(r["generated_token_ids"]) for r in rows),
                            non_eos=mean(r["stop_reason"] != "eos" for r in rows),
                        )
                    )
        result = dict(
            validation=losses(model, corpus),
            original=original,
            knowledge=knowledge_metrics(knowledge),
            categories=by_category,
            chat=chat,
            raw=raw,
            human_review="PENDING",
        )
        publish(tmp / "result.json", result)
        publish_manifest(tmp, "manifest.json", {"binding": binding})
    return result


def evaluate():
    cfg = read_json(CONFIG)
    tok, _, ev = base_assets(cfg)
    out, root, report = (
        Path(cfg["out"]),
        Path(cfg["dataset"]) / "frozen",
        Path(cfg["report"]),
    )
    val = dataset(root, "val", cfg, ev)
    complete = read_json(out / "complete.json")
    if complete["tokens"] != 100000000 or complete["binding"]["content_id"] != val[0]:
        raise ValueError("incomplete run")
    results = []
    for i in range(6):
        node = out / f"stage-{i}"
        step = read_json(node / "validation.json")["last"]
        _receipt(
            node,
            dict(binding=complete["binding"], stage=i, step=step["step"] if i else 0),
        )
        results.append(evaluate_node(node / "model.pt", tok, report / node.name, val))
    best = min(range(6), key=lambda i: results[i]["validation"]["all"]["loss"])
    decision = dict(
        best=best,
        content_id=val[0],
        results=identity(results),
        original_loss_change=results[best]["original"]["loss"]
        - results[0]["original"]["loss"],
        knowledge_change={
            k: results[best]["knowledge"]["choice_correct"][k]
            - results[0]["knowledge"]["choice_correct"][k]
            for k in ("chat", "cloze")
        },
    )
    lock = report / "selection.json"
    if lock.exists() and read_json(lock) != decision:
        raise ValueError("selection already locked")
    publish(lock, decision)
    for name, i in [("best", best), ("final", 5)]:
        src = out / f"stage-{i}" / "model.pt"
        dest = out / f"{name}.pt"
        if not dest.exists():
            os.link(src, dest)
        verify_file(dest, file_info(src))
    quant = quantized_best(out / "best.pt", tok, report / "int4")
    evaluate_node(quant, tok, report / "best-int4", val)
    test = dataset(root, "test", cfg, ev)
    if test[0] != val[0]:
        raise ValueError("changed test set")
    for name, path in [("best", out / "best.pt"), ("int4", quant)]:
        dest = report / f"test-{name}.json"
        if not dest.exists():
            model, _ = load_evaluation_model(path, tok, DEVICE)
            publish(
                dest,
                dict(
                    selection=decision,
                    weights=file_info(path),
                    test=losses(model, test),
                ),
            )
            del model
