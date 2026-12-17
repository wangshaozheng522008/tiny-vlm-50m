"""Replay audited evidence, isolate whole documents and freeze exact CLM budgets."""

from collections import Counter, defaultdict
import hashlib
import json
import random
import sqlite3
from pathlib import Path

import numpy as np

from .assessment_io import read_json, report_directory, records
from .corpus_utils import file_info, identity, verify_file
from .v5_expansion import TARGET, ROOT, OLD, sources, screen, signature
from .v5_pretrain import CONFIG, publish, windows
from .v5_sft_data import normalized, historical_admission_tasks
from .v5_sft_experiment import base_assets
from .v5_auto_review import audit, SHA

SPLITS = ("train", "val", "test")


def quotas(split):
    if split not in SPLITS:
        raise ValueError(split)
    return {k: v if split == "train" else v // 100 for k, v in TARGET.items()}


def approve(review, binding):
    if (
        review.get("model") != SHA
        or review.get("human") != "NOT_REQUIRED"
        or not review.get("calibration")
        or not review.get("groups")
        or review.get("evidence_id") != identity(binding)
    ):
        raise ValueError("unverified review")
    for group in review["groups"].values():
        if not group["size"]:
            continue
        trial = group["trials"][-1]
        records = trial["samples"]
        if (
            len(records) != min(200, trial["size"])
            or not records
            or sum(r["accepted"] is True for r in records) * 10 < 9 * len(records)
        ):
            raise ValueError("failed sampling threshold")


def replay(root, ev):
    registry = sources()
    for name, info in registry["history"].items():
        verify_file(Path(name), info)
    db = sqlite3.connect(f"file:{root / 'inventory.sqlite'}?mode=ro", uri=True)
    db.execute("begin")
    matcher, heldout = screen()
    labels = {}
    for src in registry["sources"]:
        name = src["id"]
        item = read_json(root / (name + ".json"))
        binding = dict(
            source=src,
            history=registry["history"],
            tasks=identity(historical_admission_tasks()),
            heldout=heldout,
            tokenizer=ev["tokenizer"],
            rules=file_info(Path(__file__).with_name("v5_expansion.py")),
        )
        actual = db.execute(
            "select binding,cursor,counts from progress where name=?", (name,)
        ).fetchone()

        if (
            item["binding"] != binding
            or actual[:2] != (identity(binding), item["rows"])
            or json.loads(actual[2]) != item["counts"]
        ):
            raise ValueError("source admission receipt differs")
        labels[name] = item
    history_rows = {}
    for path, info in registry["history"].items():
        if "lineage" in path:
            continue
        key, pos, counters = db.execute(
            "select binding,cursor,counts from progress where name=?", (path,)
        ).fetchone()
        if key != identity(info) or pos != sum(1 for _ in records(Path(path))):
            raise ValueError("historical index incomplete")
        history_rows[path] = json.loads(counters)
    expected = sum(r.get("history", 0) for r in history_rows.values())
    if (
        db.execute("select count(*) from docs where origin='history'").fetchone()[0]
        != expected
    ):
        raise ValueError("historical index count differs")
    review, accepted = audit(root, replay=True)
    digest = hashlib.sha256()
    totals = defaultdict(Counter)
    lineage = {
        (row["source_id"], str(row["source_record_id"]))
        for row in records(OLD / "v5-candidate-lineage.jsonl")
    }
    for key, source, kind, text, n, revision, sha in db.execute(
        "select * from pool order by id"
    ):
        canonical = normalized(text)
        check = db.execute(
            "select origin,sig from docs where digest=?",
            (hashlib.sha256(canonical.encode()).digest(),),
        ).fetchone()
        if (
            not key.startswith(source + ":")
            or source not in labels
            or identity(text) != sha
            or (source, key.split(":", 1)[1]) in lineage
            or check != ("new", signature(canonical))
            or any(hit for _, hit in matcher.iter(canonical))
        ):
            raise ValueError(
                f"changed deduplication, provenance or contamination: {key}"
            )
        digest.update(identity([key, source, kind, n, revision, sha]).encode())
        totals[source][kind] += n - 1
        totals[source]["documents"] += 1
    for name, info in labels.items():
        if any(
            totals[name][k] != info["counts"].get(k, 0) for k in (*TARGET, "documents")
        ):
            raise ValueError("pool totals differ")
    evidence = dict(
        registry=registry,
        inventory=labels,
        historical_index=history_rows,
        pool=digest.hexdigest(),
        audit=file_info(root / "audit.json"),
        reviewer=file_info(Path(__file__).with_name("v5_auto_review.py")),
    )
    review = dict(review, evidence_id=identity(evidence))
    approve(review, evidence)
    return db, evidence, review, accepted


def allocate(rows, budgets, synthetic_limit):
    """Partition by document once. Sort by seeded hash, independent of import order."""
    pools = defaultdict(list)
    for key, kind, n, synthetic in rows:
        # Use the extra brainstorming shard only after the original QA shards.
        priority = int(key.startswith("smoltalk-brainstorming:"))
        pools[kind, synthetic].append(((priority, identity([42, key])), key, n))
    for pool in pools.values():
        pool.sort(reverse=True)
    output = {split: [] for split in budgets}
    for split, targets in budgets.items():
        remaining = synthetic_limit[split]
        for kind in sorted(targets, key=lambda k: k != "dialogue"):
            need = targets[kind]
            for synthetic in (True, False):
                pool = pools[kind, synthetic]
                while need and pool and (not synthetic or remaining):
                    _, key, n = pool.pop()
                    take = min(need, n - 1, remaining if synthetic else need)
                    if take <= 0:
                        raise ValueError("empty document")
                    output[split].append(
                        dict(
                            id=key,
                            category=kind,
                            tokens=take + 1,
                            original=n,
                            synthetic=synthetic,
                        )
                    )
                    need -= take
                    if synthetic:
                        remaining -= take
            if need:
                raise ValueError(f"shortage: {split} {kind} {need}")
    return output


def pack(directory, db, selection, tokenizer):
    stats = {}
    for split, index in selection.items():
        counts = Counter()
        with (directory / f"{split}.bin").open("xb") as f:
            for row in index:
                text, revision, sha = db.execute(
                    "select text,revision,hash from pool where id=?", (row["id"],)
                ).fetchone()
                ids = tokenizer.encode_document(text, category="zh")
                if len(ids) != row["original"] or identity(text) != sha:
                    raise ValueError("re-encoding differs")
                row.update(revision=revision, sha256=sha)
                np.asarray(ids[: row["tokens"]], dtype="<u2").tofile(f)
                counts[row["category"]] += row["tokens"] - 1
        publish(directory / f"{split}.json", index)
        stats[split] = dict(
            documents=len(index),
            supervised=dict(counts),
            raw=sum(r["original"] for r in index),
            stored=sum(r["tokens"] for r in index),
            synthetic=sum(r["tokens"] - 1 for r in index if r["synthetic"]),
            padding=0,
            repeated_targets=0,
        )
    return stats


def freeze(root=ROOT):
    tokenizer, _, ev = base_assets(read_json(CONFIG))
    db, evidence, review, accepted = replay(root, ev)
    rows = (
        (key, kind, n, source.startswith("smoltalk-"))
        for key, kind, n, source in db.execute(
            "select id,category,tokens,source from pool"
        )
        if key in accepted
    )
    # Reserve independent holdouts before assigning the training tail.
    selection = allocate(
        rows,
        {s: quotas(s) for s in ("val", "test", "train")},
        dict(train=19600000, val=200000, test=200000),
    )
    dest = root / "frozen"
    ids = [r["id"] for rows in selection.values() for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("split overlap")
    if dest.exists():
        existing = read_json(dest / "manifest.json")
        if existing["inventory"] != evidence or existing["review"] != review:
            raise ValueError("existing frozen evidence differs")
        for name, info in existing["files"].items():
            verify_file(dest / name, info)
    else:
        with report_directory(dest) as directory:
            stats = pack(directory, db, selection, tokenizer)
            manifest = dict(
                files={p.name: file_info(p) for p in directory.iterdir()},
                inventory=evidence,
                review=review,
                tokenizer=ev["tokenizer"],
                statistics=stats,
            )
            publish(
                directory / "manifest.json",
                dict(content_id=identity(manifest), **manifest),
            )
    db.close()


def dataset(root, split, cfg, evidence):
    manifest = read_json(root / "manifest.json")
    cid = manifest.pop("content_id")
    if identity(manifest) != cid or manifest["tokenizer"] != evidence["tokenizer"]:
        raise ValueError("invalid frozen dataset")
    approve(manifest["review"], manifest["inventory"])
    if "registry" in manifest["inventory"]:
        registry = manifest["inventory"]["registry"]
        from .v5_expansion import REGISTRY

        if registry != read_json(REGISTRY):
            raise ValueError("registry drift")
        verify_file(root.parent / "audit.json", manifest["inventory"]["audit"])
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
        if r["id"] in seen or not 2 <= n <= r["original"]:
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
