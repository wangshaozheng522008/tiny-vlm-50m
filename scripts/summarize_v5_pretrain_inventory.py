"""Publish aggregate evidence only. This command never freezes candidates."""

from collections import Counter
from pathlib import Path
import sqlite3

from minillm.assessment_io import read_json
from minillm.corpus_utils import file_info, identity
from minillm.v5_expansion import TARGET
from minillm.v5_pretrain import CONFIG, publish
from minillm.v5_pretrain_release import quotas, split_for, SPLITS


def main():
    cfg = read_json(CONFIG)
    root = Path(cfg["dataset"])
    report = Path(cfg["report"]) / "DIAGNOSTIC_ONLY"
    run = Path(cfg["out"]) / "DIAGNOSTIC_ONLY"
    inventory = read_json(root / "inventory.json")
    legacy = read_json(root / "legacy.json")
    if identity(inventory) != legacy["inventory_sha256"]:
        raise ValueError("stale legacy audit")
    db = sqlite3.connect(f"file:{root / 'inventory.sqlite'}?mode=ro", uri=True)
    split_counts = {split: Counter() for split in SPLITS}
    categories = Counter()
    by_source = Counter()
    for key, kind, n in db.execute("select id,category,tokens from pool"):
        if key not in legacy["hits"]:
            split_counts[split_for(key)][kind] += n - 1
            categories[kind] += n - 1
            by_source[key.split(":")[0]] += n - 1
    shortages = {
        s: {k: max(0, v - split_counts[s][k]) for k, v in quotas(s).items()}
        for s in SPLITS
    }
    history = read_json(run / "history.json")
    diagnostic = read_json(run / "complete.json")
    if history[-1] != diagnostic["last"] or diagnostic["steps"] != len(history):
        raise ValueError("inconsistent diagnostic")
    output = dict(
        status="BLOCKED",
        formal_added_tokens=0,
        target=TARGET,
        inventory=inventory,
        legacy=legacy,
        review_input_sha256=identity(dict(inventory, legacy=legacy)),
        candidate_supervised=categories,
        by_source=by_source,
        candidate_splits=split_counts,
        shortages=shortages,
        probe=read_json(report / "gpu-preflight/probe.json"),
        diagnostic=diagnostic,
        diagnostic_files={
            str(p): file_info(p)
            for p in [
                run / "history.json",
                run / "state-0.pt",
                run / "state-1.pt",
                report / "paired.json",
            ]
        },
        smoke=read_json(report / "smoke.json"),
    )
    publish(Path("docs/v5-language-pretrain-assets.json"), output)


if __name__ == "__main__":
    main()
