"""Cross-check the candidate pool against earlier local pretraining releases."""

import hashlib
import json
from pathlib import Path
import sqlite3

from opencc import OpenCC

from minillm.assessment_io import read_json
from minillm.corpus_utils import file_info, identity
from minillm.v5_expansion import duplicate
from minillm.v5_pretrain import CONFIG, publish
from minillm.v5_sft_data import normalized


def main():
    root = Path(read_json(CONFIG)["dataset"])
    inputs = [
        p
        for d in [
            Path("runs/minillm-87m/corpus"),
            *[Path(f"data/processed/minillm-pilot-research-v{i}") for i in range(1, 4)],
        ]
        for p in sorted(d.glob("*.text.jsonl"))
    ]
    inputs.extend(sorted(Path("data/pretrain-minimind").glob("*.jsonl")))
    if len(inputs) < 15:
        raise ValueError("incomplete historical inventory")
    convert = OpenCC("t2s").convert
    db = sqlite3.connect(root / "legacy.sqlite", timeout=60)
    db.executescript("""
    PRAGMA cache_size=-98304;
    CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY, digest BLOB UNIQUE, sig BLOB, origin TEXT);
    CREATE TABLE IF NOT EXISTS bands(band BLOB,id INTEGER,PRIMARY KEY(band,id)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS offsets(path TEXT PRIMARY KEY,hash TEXT,pos INTEGER);
    """)
    files = {str(p): file_info(p) for p in inputs}
    key_id = db.execute("select coalesce(max(id),0) from docs").fetchone()[0]
    for p in inputs:
        sha = files[str(p)]["sha256"]
        state = db.execute(
            "select hash,pos from offsets where path=?", (str(p),)
        ).fetchone()
        if state and state[0] != sha:
            raise ValueError("history changed")
        with p.open("rb") as f:
            f.seek(state[1] if state else 0)
            for i, line in enumerate(f, 1):
                text = normalized(convert(json.loads(line)["text"]))
                if len(text) >= 5:
                    key_id += 1
                    duplicate(db, key_id, text, True)
                if i % 5000 == 0:
                    db.execute(
                        "replace into offsets values(?,?,?)", (str(p), sha, f.tell())
                    )
                    db.commit()
            db.execute("replace into offsets values(?,?,?)", (str(p), sha, f.tell()))
            db.commit()
    inventory = sqlite3.connect(f"file:{root / 'inventory.sqlite'}?mode=ro", uri=True)
    inventory.execute("begin")
    state = json.loads(inventory.execute("select data from progress").fetchone()[0])
    for name, info in state["binding"]["sources"].items():
        if state["offsets"][name][0] != info["file"]["bytes"]:
            raise ValueError(
                "candidate inventory still running, rerun after completion"
            )
    hits = {}
    db.execute("begin")
    digest = hashlib.sha256()
    for key, kind, text, n in inventory.execute("select * from pool order by id"):
        digest.update(identity([key, kind, text, n]).encode())
        # Never index the candidate as history.
        db.execute("savepoint candidate")
        reason = duplicate(db, -1, normalized(text))
        db.execute("rollback to candidate")
        db.execute("release candidate")
        if reason:
            hits[key] = reason
    publish(
        root / "legacy.json",
        dict(
            files=files,
            inventory_sha256=identity(state),
            pool_sha256=digest.hexdigest(),
            unique=db.execute("select count(*) from docs").fetchone()[0],
            hits=hits,
        ),
    )


if __name__ == "__main__":
    main()
