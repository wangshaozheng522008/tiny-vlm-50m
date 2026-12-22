"""Explicit PR #23 publication after all local measurements and tests succeed."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from xml.etree import ElementTree

from minillm.assessment_io import read_json
from minillm.corpus_utils import file_info, verify_file
from minillm.v5_pretrain import publish

BRANCH = "feat/v5-language-pretrain-100m"
API = "repos/wangshaozheng522008/tiny-vlm-50m/pulls/23"
REPORT = Path("reports/v5-auto-100m")
RUN = Path("runs/v5-auto-100m")
DEST = Path("docs/v5-pretrain-results")
DOC = Path("docs/v5-language-pretrain-100m.md")


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def network_command(*args):
    """Retry transient network failures without restarting completed local tests."""
    for attempt in range(10):
        try:
            return command(*args)
        except subprocess.CalledProcessError:
            if attempt == 9:
                raise
            time.sleep(min(120, 10 * (attempt + 1)))


def render():
    from report_v5_auto import main

    main()
    data = read_json(REPORT / "publish/results.json")
    done = read_json(RUN / "complete.json")
    decision = data["selection"]
    if (
        done["tokens"] != 100000000
        or data["int4"]["bytes"] > 50000000
        or data["content_id"] != decision["content_id"]
        or len(data["metrics"]) != 7
    ):
        raise ValueError("missing acceptance evidence")
    for name in ("best", "int4"):
        folder = REPORT / ("test-" + name)
        anchor = read_json(REPORT / ("test-" + name + "-receipt.json"))
        verify_file(folder / "manifest.json", anchor["manifest"])
        verify_file(folder / "windows.jsonl", anchor["raw"])
        verify_file(
            folder / "result.json",
            read_json(folder / "manifest.json")["files"]["result.json"],
        )
    for name in data["metrics"]:
        for split, evidence in read_json(REPORT / (name + "-grades.json")).items():
            if (
                not evidence["predictions"]
                or len(evidence["grade_files"]) != evidence["predictions"]
            ):
                raise ValueError(f"incomplete scoring {name} {split}")
    return data, done


def main(expected):
    if (
        command("git", "branch", "--show-current") != BRANCH
        or command("git", "rev-parse", "HEAD") != expected
        or command(
            "git",
            "status",
            "--porcelain",
            "--",
            str(DOC),
            str(DEST),
            "src",
            "tests",
            "configs",
            "scripts",
        )
    ):
        raise ValueError("unexpected worktree or branch")
    pr = json.loads(network_command("gh", "api", API))
    if (
        pr["state"] != "open"
        or pr["head"]["sha"] != expected
        or pr["head"]["ref"] != BRANCH
        or not pr["draft"]
    ):
        raise ValueError("PR changed")
    data, done = render()
    xml = REPORT / "pytest-final.xml"
    with (REPORT / "pytest-final.log").open("w") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-o",
                "addopts=",
                "-q",
                f"--junitxml={xml}",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    cases = list(ElementTree.parse(xml).iter("testcase"))
    if len(cases) < 1175 or any(len(case) for case in cases):
        raise ValueError("full suite not clean")
    if command("git", "rev-parse", "HEAD") != expected or command(
        "git",
        "status",
        "--porcelain",
        "--",
        str(DOC),
        str(DEST),
        "src",
        "tests",
        "configs",
        "scripts",
    ):
        raise ValueError("checkout changed during validation")
    n = len(cases)
    data["pytest"] = dict(
        tested_commit=expected,
        passed=n,
        failed=0,
        skipped=0,
        junit=file_info(xml),
        log=file_info(REPORT / "pytest-final.log"),
    )
    publish(REPORT / "publish/results.json", data)
    DEST.mkdir(exist_ok=False)
    for name in ("results.md", "results.json", "loss.svg", "knowledge.svg"):
        (DEST / name).write_bytes((REPORT / "publish" / name).read_bytes())
    original = DOC.read_text()
    header = f"**完成 100,000,000 个新增监督 Token · Improved using Qwen**。见 [正式实验报告](v5-pretrain-results/results.md) 和 [实测资产摘要](v5-pretrain-results/results.json)。全量 pytest {n} 项通过，0 失败、0 跳过。人工评分 NOT_REQUIRED。"
    DOC.write_text(original.replace(original.splitlines()[2], header))
    command("git", "add", "--", str(DEST), str(DOC))
    command(
        "git",
        "commit",
        "--only",
        "-m",
        "Report PR23 measured 100M-token training, evaluation and INT4 results",
        "--",
        str(DEST),
        str(DOC),
    )
    network_command("git", "push", "origin", f"HEAD:refs/heads/{BRANCH}")
    published_head = command("git", "rev-parse", "HEAD")
    # GitHub may expose the old PR head briefly after accepting the push.
    for _ in range(60):
        remote = json.loads(network_command("gh", "api", API))
        if remote["state"] != "open" or remote["head"]["ref"] != BRANCH:
            raise ValueError("PR branch or state changed during publication")
        if remote["head"]["sha"] == published_head:
            break
        if remote["head"]["sha"] != expected:
            raise ValueError("unexpected PR head during publication")
        time.sleep(2)
    else:
        raise ValueError("PR head did not refresh after push")
    base = data["metrics"]["stage-0"]
    last = data["metrics"]["stage-5"]

    def summary(r):
        k = r["knowledge"]
        return f"{r['validation']['all']['loss']:.4f} | {r['original']['loss']:.4f} | {k['choice_correct']['chat']}/97 | {k['choice_correct']['cloze']}/97"

    body = f"""## 已完成 100M 中文继续预训练

Improved using Qwen。限内部非商业研究。PR #21 Base 重新初始化 AdamW，单轮新增 100,000,000 个监督目标，累计 120,001,696。独立 Val 和 Test 各 1,000,000。按新 Val 选中阶段 {data["selection"]["best"]}，最终阶段单独保存。

|节点|新 Val Loss|原 Val Loss|Chat 排名|填空排名|
|---|---:|---:|---:|---:|
|Base|{summary(base)}|
|100M|{summary(last)}|

训练更新计时 {done["training_seconds"] / 3600:.2f} 小时，峰值分配 {done["peak_bytes"]:,} 字节。INT4 为 {data["int4"]["bytes"]:,} 字节。全量 pytest {n} 项通过。模型抽检与自动评分均有误判风险，人工评分 NOT_REQUIRED。

[报告及复现](docs/v5-language-pretrain-100m.md) · [曲线、30 组对比和建议](docs/v5-pretrain-results/results.md)。等待审查，不自动合并。
"""
    body_path = REPORT / "pr-final.md"
    body_path.write_text(body, encoding="utf-8")
    updated = json.loads(
        network_command("gh", "api", "-X", "PATCH", API, "-F", f"body=@{body_path}")
    )
    if updated["head"]["sha"] != published_head:
        raise ValueError("PR head changed")
    for attempt in range(10):
        current = json.loads(network_command("gh", "api", API))
        if current["head"]["sha"] != published_head or current["state"] != "open":
            raise ValueError("PR changed before ready-for-review")
        if not current["draft"]:
            return
        try:
            command("gh", "pr", "ready", "23")
        except subprocess.CalledProcessError:
            if attempt == 9:
                raise
        time.sleep(5)
    current = json.loads(network_command("gh", "api", API))
    if current["draft"] or current["head"]["sha"] != published_head:
        raise ValueError("ready-for-review was not confirmed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish-expected-head", required=True)
    main(parser.parse_args().publish_expected_head)
