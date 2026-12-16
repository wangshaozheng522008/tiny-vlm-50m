"""Freeze a reviewed candidate inventory and verify single-pass training inputs."""

import hashlib
import random
import sqlite3
from pathlib import Path

import numpy as np

from .assessment_io import read_json, report_directory
from .corpus_utils import file_info, identity, verify_file
from .v5_expansion import TARGET, sources
from .v5_pretrain import CONFIG, publish, windows
from .v5_sft_experiment import base_assets

SPLITS = ("train", "val", "test")


def quotas(split):
    return {k: v if split == "train" else v // 100 for k, v in TARGET.items()}


def split_for(key):
    value = int(hashlib.sha256(("42:" + key).encode()).hexdigest(), 16) % 100
    return "val" if value == 0 else "test" if value == 1 else "train"


def approve(review, binding):
    if (
        review.get("decision") != "APPROVED"
        or review.get("scope") != "v5-language-pretrain-100m-v1"
        or review.get("inventory_sha256") != identity(binding)
        or not review.get("reviewer")
        or not review.get("license_evidence")
        or any(
            review.get(k) != "PASS"
            for k in ("fluency", "facts", "context", "category", "historical_dedup")
        )
    ):
        raise ValueError(
            "BLOCKED: missing scope approval or independent quality review"
        )


def freeze():
    cfg = read_json(CONFIG)
    root = Path(cfg["dataset"])
    tokenizer, _, ev = base_assets(cfg)
    db = sqlite3.connect(f"file:{root / 'inventory.sqlite'}?mode=ro", uri=True)
    db.execute("begin")
    import json

    snapshot = json.loads(db.execute("select data from progress").fetchone()[0])
    if (
        snapshot != read_json(root / "inventory.json")
        or snapshot["binding"]["sources"] != sources()
    ):
        raise ValueError("inventory changed")
    legacy = read_json(root / "legacy.json")
    digest = hashlib.sha256()
    for row in db.execute("select * from pool order by id"):
        digest.update(identity(row).encode())
    if (
        legacy["inventory_sha256"] != identity(snapshot)
        or legacy["pool_sha256"] != digest.hexdigest()
    ):
        raise ValueError("historical audit or candidate pool changed")
    for path, info in legacy["files"].items():
        verify_file(Path(path), info)
    snapshot["legacy"] = legacy
    if not (root / "review.json").is_file():
        raise ValueError("BLOCKED: missing 100M source approval and quality review")
    review = read_json(root / "review.json")
    approve(review, snapshot)
    with report_directory(root / "frozen") as directory:
        stats = {}
        for split in SPLITS:
            remaining = quotas(split)
            index = []
            with (directory / f"{split}.bin").open("xb") as f:
                for key, kind, text, n in db.execute("select * from pool order by id"):
                    if key in legacy["hits"] or key in review.get("excluded_ids", []):
                        continue
                    if not remaining[kind] or split_for(key) != split:
                        continue
                    ids = tokenizer.encode_document(text, category="zh")
                    if len(ids) != n:
                        raise ValueError("re-encoding differs")
                    take = min(remaining[kind], n - 1)
                    # A partial final document retains its true next tokens, never a synthetic EOS.
                    np.asarray(ids[: take + 1], dtype="<u2").tofile(f)
                    index.append(
                        dict(id=key, category=kind, tokens=take + 1, original=n)
                    )
                    remaining[kind] -= take
            if any(remaining.values()):
                raise ValueError(f"BLOCKED: {split} shortages {remaining}")
            publish(directory / f"{split}.json", index)
            stats[split] = dict(
                documents=len(index),
                supervised=quotas(split),
                raw=sum(r["original"] for r in index),
                stored=sum(r["tokens"] for r in index),
                padding=0,
                repeated_targets=0,
            )
        manifest = dict(
            files={p.name: file_info(p) for p in directory.iterdir()},
            inventory=snapshot,
            review=review,
            tokenizer=ev["tokenizer"],
            statistics=stats,
        )
        publish(
            directory / "manifest.json", dict(content_id=identity(manifest), **manifest)
        )
    db.close()


def dataset(root, split, cfg, evidence):
    manifest = read_json(root / "manifest.json")
    cid = manifest.pop("content_id")
    if identity(manifest) != cid or manifest["tokenizer"] != evidence["tokenizer"]:
        raise ValueError("invalid frozen dataset")
    approve(manifest["review"], manifest["inventory"])
    for suffix in ("bin", "json"):
        name = f"{split}.{suffix}"
        verify_file(root / name, manifest["files"][name])
    data = np.memmap(root / f"{split}.bin", dtype="<u2", mode="r")
    rows = read_json(root / f"{split}.json")
    remaining = quotas(split)
    seen = set()
    plan = []
    categories = {}
    offset = 0
    for r in rows:
        n = r["tokens"]
        if (
            split_for(r["id"]) != split
            or r["id"] in seen
            or not 2 <= n <= r["original"]
        ):
            raise ValueError("invalid document split")
        seen.add(r["id"])
        remaining[r["category"]] -= n - 1
        for j, k in windows([n], cfg["max_seq_len"]):
            plan.append((offset + j, k))
            categories[offset + j] = r["category"]
        offset += n
    if any(remaining.values()) or offset != len(data) or data.max() >= 24576:
        raise ValueError("invalid training budget or vocabulary")
    random.Random(cfg["seed"]).shuffle(plan)
    return cid, data, plan, categories
