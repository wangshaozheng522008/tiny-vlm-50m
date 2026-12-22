"""Generate a 30-prompt diagnostic appendix, never used for selection."""

from pathlib import Path

import torch

from minillm.assessment_io import read_json
from minillm.corpus_utils import file_info, verify_file
from minillm.evaluation import EvaluationConfig
from minillm.language_generation_analysis import STRATEGIES, batch_generations
from minillm.v5_language_training import EVALUATION_CONFIG
from minillm.v5_pretrain import CONFIG, DEVICE, publish
from minillm.v5_sft_data import historical_tasks
from minillm.v5_sft_experiment import base_assets, load_base


@torch.inference_mode()
def main():
    cfg = read_json(CONFIG)
    torch.set_num_threads(1)
    tokenizer, path, ev = base_assets(cfg)
    model = load_base(path).eval().to(DEVICE)
    run = Path(cfg["out"]) / "DIAGNOSTIC_ONLY"
    report = Path(cfg["report"]) / "DIAGNOSTIC_ONLY"
    receipt = read_json(run / "latest.json")
    state_path = run / receipt["name"]
    verify_file(state_path, receipt["file"])
    state = torch.load(state_path, map_location="cpu", mmap=True, weights_only=False)
    if (
        state["binding"]["base"] != ev
        or not state["binding"]["diagnostic"]
        or state["binding"]["config"] != file_info(CONFIG)
        or len(state["history"]) != 100
    ):
        raise ValueError("incorrect diagnostic")
    tasks = [dict(r, generation_mode="raw") for r in historical_tasks()[0][::10]]
    generations = {}
    for name in ("base", "short_run"):
        if name == "short_run":
            model.load_state_dict(state["model"])
        generations[name] = batch_generations(
            model,
            tokenizer,
            tasks,
            EvaluationConfig(**read_json(EVALUATION_CONFIG)),
            STRATEGIES["greedy"],
            1.0,
            batch_size=24,
            scored=True,
        )
    publish(
        report / "paired.json",
        dict(
            state=receipt, base_evidence=ev, protocol=file_info(EVALUATION_CONFIG), **generations
        ),
    )
    lines = [
        "# 仅供诊断的 30 组续写",
        "",
        "使用 300 题原顺序的第 1、11、21 至 291 项。两侧均为 Raw Greedy，种子 42，上限 96 Token。右列只经过历史 Train 上的 100 步诊断，未使用新增语料。换行显示为 ↵，空串显示为 ∅。人工评分 PENDING。",
        "",
        "| 编号 | 提示 | PR #21 Base | DIAGNOSTIC_ONLY 第 100 步 |",
        "|---|---|---|---|",
    ]
    import html

    def escape(text):
        return html.escape(text).replace("|", "&#124;").replace("\n", "↵") or "∅"

    for a, b in zip(generations["base"], generations["short_run"], strict=True):
        lines.append(
            "| "
            + " | ".join(
                map(
                    escape, [a["id"], a["prompt"], a["decoded_text"], b["decoded_text"]]
                )
            )
            + " |"
        )
    Path("docs/v5-language-pretrain-diagnostic.md").write_text(
        "\n".join(lines) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
