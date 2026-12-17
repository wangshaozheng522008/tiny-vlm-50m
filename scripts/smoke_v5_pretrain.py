"""CPU-only Base FP32/INT4 round-trip and historical diagnostic replay."""

from pathlib import Path
from statistics import mean

import torch

from minillm.assessment_io import read_json, records
from minillm.corpus_utils import file_info
from minillm.evaluation import load_evaluation_model
from minillm.v5_pretrain import CONFIG, publish
from minillm.v5_pretrain_campaign import knowledge_metrics
from minillm.v5_sft_data import historical_tasks
from minillm.v5_sft_evaluation import _receipt, quantized_best, verify_diagnostic
from minillm.v5_sft_experiment import base_assets


def main():
    cfg = read_json(CONFIG)
    torch.set_num_threads(2)
    tokenizer, base, ev = base_assets(cfg)
    out = Path(cfg["report"]) / "DIAGNOSTIC_ONLY"
    int4 = quantized_best(base, tokenizer, out / "cpu-base-int4")
    result = {"base": ev, "int4": file_info(int4)}
    prompt = torch.tensor(
        [tokenizer.encode_document("春天来了，公园里的花开了。", category="zh")]
    )
    with torch.inference_mode():
        for key, path in [("fp32", base), ("int4_reloaded", int4)]:
            model, _ = load_evaluation_model(path, tokenizer, torch.device("cpu"))
            output = model(prompt, labels=prompt)
            ids = model.generate(prompt[:, :-1], max_new_tokens=8, temperature=0.0)
            if not output.loss.isfinite() or ids.shape[1] < prompt.shape[1]:
                raise ValueError("CPU inference failed")
            result[key] = dict(
                loss=output.loss.item(), tokens=output.num_loss_tokens, ids=ids.tolist()
            )
            del model
    old = Path("reports/v5-language-sft-5k-v1")
    folder = old / "evaluation/base20m"
    _receipt(folder, read_json(folder / "manifest.json")["binding"])
    raw = [
        r
        for r in records(folder / "historical-continuation.jsonl")
        if r["strategy"] == "greedy"
    ]
    tasks, world = historical_tasks()
    knowledge = list(records(folder / "historical-knowledge.jsonl"))
    if [r["id"] for r in raw] != [r["id"] for r in tasks] or [
        r["id"] for r in knowledge
    ] != [r["id"] for r in world]:
        raise ValueError("historical populations differ")
    scores = read_json(folder / "result.json")
    result["historical_base"] = dict(
        manifest=file_info(folder / "manifest.json"),
        knowledge=knowledge_metrics(knowledge),
        categories={
            k: knowledge_metrics(
                [r for r, t in zip(knowledge, world, strict=True) if t["category"] == k]
            )
            for k in sorted({t["category"] for t in world})
        },
        original=scores["loss"]["original_v5_val"]["loss"],
        ppl=scores["loss"]["original_v5_val"]["perplexity"],
        length=mean(len(r["generated_token_ids"]) for r in raw),
        raw={
            k: scores["raw"][0][k]
            for k in (
                "ended",
                "mean_token_4gram_repeat_ratio",
                "mean_character_3gram_repeat_ratio",
            )
        },
    )
    diag = old / "diagnostic-result"
    data = {
        r["id"]: r
        for r in records("artifacts/v5-language-sft-5k-v1/frozen/train.jsonl")
    }
    picked = [data[k] for k in read_json(old / "diagnostic-selection.json")]
    verify_diagnostic(
        diag,
        picked,
        tokenizer,
        read_json(diag / "manifest.json")["binding"],
        read_json(diag / "result.json")["learning_curve"],
        0,
    )
    publish(out / "smoke.json", result)


if __name__ == "__main__":
    main()
