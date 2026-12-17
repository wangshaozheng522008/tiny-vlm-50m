"""Generate the PR23 appendix from immutable local measurement receipts."""

from html import escape
from pathlib import Path
from statistics import mean

from minillm.assessment_io import read_json, records
from minillm.corpus_utils import file_info, verify_file
from minillm.v5_pretrain import campaign_settings, publish
from minillm.v5_pretrain_release import quotas
from minillm.v5_sft_evaluation import RUBRIC, _receipt


def curve(series):
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="320" viewBox="0 0 840 320">',
        '<rect width="840" height="320" fill="white"/>',
    ]
    values = [v for row in series.values() for _, v in row]
    low, high = min(values), max(values)
    width = max(high - low, 0.0001)
    for n in range(6):
        x = 70 + 146 * n
        lines.append(
            f'<path d="M{x} 45V275" stroke="#dae2ec"/><text x="{x}" y="300" text-anchor="middle">{20 * n}M</text>'
        )
        y = 275 - 46 * n
        lines.append(
            f'<path d="M70 {y}H800" stroke="#dae2ec"/><text x="62" y="{y + 4}" text-anchor="end">{low + width * n / 5:.3f}</text>'
        )
    for i, (label, row) in enumerate(series.items()):
        color = ["#305bb6", "#dd5828", "#009277", "#9752be"][i]
        points = " ".join(
            f"{70 + 730 * x / 1e8:.2f},{275 - 230 * (v - low) / width:.2f}"
            for x, v in row
        )
        lines.append(
            f'<text x="{70 + 180 * i}" y="26" fill="{color}">{escape(label)}</text><polyline points="{points}" stroke="{color}" stroke-width="2" fill="none"/>'
        )
    return "\n".join(lines + ["</svg>"])


def surface(text):
    return escape(text).replace("|", "&#124;").replace("\n", "↵") or "∅"


def main():
    cfg = campaign_settings()
    report = Path(cfg["report"])
    root = Path(cfg["dataset"]) / "frozen"
    out = Path(cfg["out"])
    dest = report / "publish"
    dest.mkdir(parents=True, exist_ok=True)
    manifest = read_json(root / "manifest.json")
    done = read_json(out / "complete.json")
    history = read_json(out / "history.json")
    if (
        done["tokens"] != 100000000
        or done["last"] != history[-1]
        or done["binding"]["content_id"] != manifest["content_id"]
        or any(
            manifest["statistics"][s]["supervised"] != quotas(s)
            for s in ("train", "val", "test")
        )
    ):
        raise ValueError("unverified budget")
    selection = read_json(report / "selection.json")
    names = [*(f"stage-{i}" for i in range(6)), "best-int4"]
    best = names[selection["best"]]
    verify_file(out / "best.pt", file_info(out / best / "model.pt"))
    verify_file(out / "final.pt", file_info(out / "stage-5/model.pt"))
    quant = file_info(report / "int4/model-int4.pt")
    if quant["bytes"] > 50000000:
        raise ValueError("over budget")
    results = {}
    grades = {}
    tokens = []
    for name in names:
        folder = report / name
        binding = read_json(folder / "manifest.json")["binding"]
        _receipt(folder, binding)
        results[name] = read_json(folder / "result.json")
        grades[name] = read_json(report / (name + "-grades.json"))
        if name != "best-int4":
            step = read_json(out / name / "validation.json")["last"]
            tokens.append(step["tokens"] if step else 0)
    lines = [
        "# PR #23 正式继续预训练实测附录",
        "",
        "Improved using Qwen · 内部非商业研究 · 人工评分 NOT_REQUIRED",
        "",
        f"数据 Content ID 为 {manifest['content_id']}。正式新增 100,000,000 个目标，累计 120,001,696。另行诊断消费不计入预算。选模采用新验证集最低 Loss，同分取较早节点，选中 {best}。最终模型单独保留为 stage-5。",
        "",
        f"共 {len(history):,} 次更新。更新计时 {done['training_seconds'] / 3600:.3f} 小时，不含检查点及验证。每秒 {done['tokens'] / done['training_seconds']:.2f} 个目标，峰值分配 {done['peak_bytes']:,} 字节。INT4 文件 {quant['bytes']:,} 字节。",
        "",
        "## 数据与抽检",
        "",
        "| 分组 | 候选数 | 各轮通过数 / 样本数 | 可选数 |",
        "|---|---:|---|---:|",
    ]
    for key, group in manifest["review"]["groups"].items():
        trials = group["trials"]
        score = "，".join(
            f"{sum(e['accepted'] for e in t['samples'])}/{len(t['samples'])}"
            for t in trials
        )
        lines.append(f"|{key}|{trials[0]['size']}|{score}|{group['size']}|")
    for split, stat in manifest["statistics"].items():
        lines.append(
            f"\n{split} 包含 {stat['documents']} 篇，截断前 {stat['raw']} Token，实际存储 {stat['stored']}，监督 {sum(stat['supervised'].values())}，其中合成 {stat['synthetic']}。重复消费及填充均为 0。"
        )
    lines.extend(
        [
            "",
            "## 语言建模",
            "",
            "![每百步平均训练损失和验证损失](loss.svg)",
            "",
            "| 节点 | 新增目标 | 原 Val Loss / PPL | 新 Val Loss / PPL | 百科 | 通用 | 生活 | 对话 | Token 四元重复 | 字符三元重复 | 平均长度 | 未输出 EOS |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for i, name in enumerate(names):
        result = results[name]
        orig, val = result["original"], result["validation"]
        raw = next(r for r in result["raw"] if r["strategy"] == "greedy")
        cats = "|".join(f"{val[k]['loss']:.4f}" for k in quotas("val"))
        lines.append(
            f"|{name}|{tokens[i] if i < 6 else tokens[selection['best']]}|{orig['loss']:.4f} / {orig['perplexity']:.2f}|{val['all']['loss']:.4f} / {val['all']['ppl']:.2f}|{cats}|{raw['mean_token_4gram_repeat_ratio']:.2%}|{raw['mean_character_3gram_repeat_ratio']:.2%}|{raw['length']:.2f}|{raw['non_eos']:.2%}|"
        )
    training = []
    for i in range(0, len(history), 100):
        block = history[i : i + 100]
        training.append((block[-1]["tokens"], mean(r["loss"] for r in block)))
    (dest / "loss.svg").write_text(
        curve(
            {
                "train": training,
                "new val": [
                    (x, results[n]["validation"]["all"]["loss"])
                    for x, n in zip(tokens, names)
                ],
                "V5 val": [
                    (x, results[n]["original"]["loss"]) for x, n in zip(tokens, names)
                ],
            }
        )
    )
    lines.extend(
        [
            "",
            "## 知识识别",
            "",
            "![历史知识题正确率](knowledge.svg)",
            "",
            "| 节点 | 自由问答 | 自由填空 | Chat 排名 | 填空排名 | 随机 | Chat 差值 | 填空差值 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    series = {k: [] for k in ("chat", "cloze", "chance")}
    for i, name in enumerate(names):
        k = results[name]["knowledge"]
        lines.append(
            f"|{name}|{k['free_chat_correct']}/97|{k['free_cloze_correct']}/97|{k['choice_correct']['chat']}/97|{k['choice_correct']['cloze']}/97|{k['mean_chance']:.2%}|{k['chat_mean_logp_gap']:.4f}|{k['cloze_mean_logp_gap']:.4f}|"
        )
        if i < 6:
            for key in series:
                series[key].append(
                    (
                        tokens[i],
                        k["mean_chance"]
                        if key == "chance"
                        else k["choice_correct"][key] / 97,
                    )
                )
    (dest / "knowledge.svg").write_text(curve(series))
    lines.extend(
        [
            "",
            "## 独立模型评分",
            "",
            "固定 Greedy，Qwen3-4B，分母为可判定项。单轮不计上下文。评分受小模型能力、参考答案及输出格式影响。",
            "",
            "| 节点 | 集合 | 切题 | 流畅 | 完整 | 事实 | 指令 | 上下文 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in names:
        for split, g in grades[name].items():
            rates = "|".join(
                f"{g['rates'][k]:.2%}" if g["rates"][k] is not None else "无适用项"
                for k in RUBRIC
            )
            lines.append(f"|{name}|{split}|{rates}|")
    test = {
        name: read_json(report / f"test-{name}" / "result.json")
        for name in ("best", "int4")
    }
    lines.append(
        f"\n锁定选模后 Test Loss 分别为 FP32 {test['best']['all']['loss']:.4f}，INT4 {test['int4']['all']['loss']:.4f}。"
    )
    delta = (
        results["stage-5"]["validation"]["all"]["loss"]
        - results["stage-0"]["validation"]["all"]["loss"]
    )
    stable = all(
        v > c
        for key in ("chat", "cloze")
        for (_, v), (_, c) in zip(series[key][-3:], series["chance"][-3:])
    )
    lines.extend(
        [
            "",
            "## 诊断与建议",
            "",
            f"终点相对 Base 的新 Val Loss 变化为 {delta:+.4f}。最后三个阶段两类候选识别均超过随机期望的条件{'满足' if stable else '未满足'}，此处没有统计显著性保证。最优节点原 V5 Val Loss 变化 {selection['original_loss_change']:+.4f}。",
        ]
    )
    if delta < 0 and stable and selection["original_loss_change"] <= 0:
        lines.append(
            "建议从选定节点进行小规模 SFT 对照，保留遗忘评测后再决定是否扩大训练。"
        )
    else:
        lines.append(
            "建议先复核失败项与领域分布，在扩大到 500M 前做小规模消融，暂缓 1B 和大规模 SFT。"
        )
    lines.extend(
        [
            "",
            "## 30 组固定续写",
            "",
            "| 任务 | 提示 | Base | 新增 100M |",
            "|---|---|---|---|",
        ]
    )

    def greedy(name):
        return [
            r for r in records(report / name / "raw.jsonl") if r["strategy"] == "greedy"
        ][::10]

    before, after = greedy("stage-0"), greedy("stage-5")
    if len(before) != 30:
        raise ValueError("incomplete comparisons")
    for a, b in zip(before, after, strict=True):
        if a["id"] != b["id"]:
            raise ValueError("wrong comparison")
        lines.append(
            "| "
            + " | ".join(
                map(
                    surface,
                    [a["id"], a["prompt"], a["decoded_text"], b["decoded_text"]],
                )
            )
            + " |"
        )
    (dest / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    publish(
        dest / "results.json",
        dict(
            content_id=manifest["content_id"],
            statistics=manifest["statistics"],
            selection=selection,
            models={n: file_info(out / n / "model.pt") for n in names[:-1]},
            int4=quant,
            metrics=results,
            test=test,
            history=file_info(out / "history.json"),
            report=file_info(dest / "results.md"),
        ),
    )


if __name__ == "__main__":
    main()
