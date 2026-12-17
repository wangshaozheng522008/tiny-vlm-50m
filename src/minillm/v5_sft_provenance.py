"""Replay candidate admission against separately supplied source evidence."""
import json
import os
from pathlib import Path
import re

from .assessment_io import read_json, records
from .corpus_utils import file_info, identity, verify_file

SPLITS = ("train", "val", "test")
FIELDS = ("topic", "topic_category", "fact_family", "question_family", "dialogue_family", "messages")


def reference(path):
    return {"path": str(path.resolve()), "file": file_info(path)}


def verified_path(ref):
    path = Path(ref["path"])
    roots = json.loads(os.environ.get("MINILLM_ASSET_ROOTS", "{}"))
    for old in sorted(roots, key=len, reverse=True):
        if not Path(old).is_absolute() or not Path(roots[old]).is_absolute():
            raise ValueError("asset roots must be absolute")
        if path.is_relative_to(old):
            root = Path(roots[old]).resolve()
            path = (root / path.relative_to(old)).resolve()
            if not path.is_relative_to(root):
                raise ValueError("asset path escapes mapped root")
            break
    verify_file(path, ref["file"])
    return path


def allowed_splits(receipt, model):
    if (any(not receipt.get(key) for key in ("model", "source", "evidence", "scope"))
            or receipt.get("scope") not in ("training_allowed", "evaluation_only")
            or type(receipt.get("historical_answers_visible")) is not bool):
        raise ValueError("missing model authorization or historical context declaration")
    models = receipt.get("actual_models", [receipt["model"]])
    if (not isinstance(models, list) or any(not isinstance(m, str) or not m for m in models)
            or not isinstance(model, str) or model not in models):
        raise ValueError("generation model outside authorization")
    defaults = list(SPLITS if receipt["scope"] == "training_allowed" else SPLITS[1:])
    allowed = receipt.get("allowed_splits", defaults)
    if (not isinstance(allowed, list) or not allowed or any(not isinstance(s, str) for s in allowed)
            or len(set(allowed)) != len(allowed)
            or not set(allowed) <= set(defaults)):
        raise ValueError("invalid authorization split scope")
    return [split for split in SPLITS if split in allowed
            and (split != "train" or not receipt["historical_answers_visible"])]


def bind_candidate(row, key, spec, model, receipt):
    from .v5_sft_data import TRAIN, validate_messages

    allowed = allowed_splits(receipt, model)
    if spec["split"] not in allowed:
        raise ValueError("batch split outside authorization or contaminated generation context")
    validate_messages(row["messages"])
    message_sha = identity(row["messages"])
    if row.get("split", spec["split"]) != spec["split"] or row.get("message_sha256", message_sha) != message_sha:
        raise ValueError("original row metadata differs from its registered split or messages")
    candidate = {**row, **{k: spec[k] for k in ("topic", "topic_category") if k in spec}}
    if (candidate.get("topic_category") not in TRAIN
            or any(not isinstance(candidate.get(k), str) or not candidate[k].strip() for k in FIELDS[:-1])):
        raise ValueError("invalid original topic/category/family")
    return {**{k: candidate[k] for k in FIELDS}, "id": key, "split": spec["split"],
            "message_sha256": message_sha,
            "generation": {"batch": spec["id"], "model": model, "scope": receipt["scope"],
                           "authorization_sha256": identity(receipt), "allowed_splits": allowed}}


def replay_batch(manifest_path, *, verified_weights=None):
    """The batch manifest and authorization are inputs, separate from collection output."""
    manifest = read_json(manifest_path)
    spec = manifest["batch"]
    key = spec["id"]
    if (manifest["schema_version"] != 2 or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", key)
            or spec["split"] not in SPLITS):
        raise ValueError("invalid original batch manifest")
    auth_path = verified_path(manifest["authorization"])
    receipt = read_json(auth_path)
    model, kind = manifest["model"], manifest["mode"]
    originals = [verified_path(ref) for ref in manifest["originals"]]
    if not originals:
        raise ValueError("missing original batch output")
    rows = []
    if kind == "offline":
        if len(originals) != 1 or receipt.get("api_calls") != 0 or any(
                not receipt.get(k) for k in ("prompt", "parameters", "usage")):
            raise ValueError("incomplete offline source receipt")
        rows = [(f"{key}-{i:03}", row) for i, row in enumerate(records(originals[0]), 1)]
        if not 50 <= len(rows) <= 100:
            raise ValueError("offline batch must contain 50–100 rows")
    elif kind == "api":
        profile_path = verified_path(manifest["profile"])
        profile = read_json(profile_path)
        if len(originals) != 2:
            raise ValueError("API batch requires original candidate and family output")
        saved, family = (read_json(path) for path in originals)
        if (profile["authorization"] != receipt or
                any(r["batch"] != spec or r["profile"] != identity(profile) for r in (saved, family))
                or saved["model"] != model or family["model"] not in receipt.get("actual_models", [receipt["model"]])
                or not saved.get("api_response_id")):
            raise ValueError("API batch identity or authorized provider model differs")
        raw = {identity({k: row.get(k) for k in ("messages", *FIELDS[2:5])})
               for row in saved["raw_rows"] if isinstance(row, dict)}
        families = {tuple(row[key] for key in FIELDS[2:5]) for row in family["rows"]}
        if any(identity(row) not in raw or tuple(row[key] for key in FIELDS[2:5]) not in families
               for row in saved["rows"]):
            raise ValueError("API candidate differs from original model output or family plan")
        rows = [(f"{key}-{i:03}", row) for i, row in enumerate(saved["rows"], 1)]
    elif kind == "local":
        if verified_weights is None:
            verified_weights = set()
        weight_ref = manifest["weights"]
        weight_id = identity(weight_ref)
        if weight_id not in verified_weights:
            verified_path(weight_ref)
            verified_weights.add(weight_id)
        profile = read_json(verified_path(manifest["profile"]))
        if (profile["model"] != model or profile["model_source"] != receipt["source"]
                or profile["historical_answers_visible"] != receipt["historical_answers_visible"]
                or profile["license"] != receipt["evidence"]["license"]
                or spec not in profile["batch_plan"]
                or weight_ref["file"] != profile["weights"]):
            raise ValueError("local profile/model evidence differs")
        if len(originals) * 5 != spec["count"]:
            raise ValueError("local batch does not cover its planned units")
        attempts = manifest["attempts"]
        for unit, original in enumerate(originals):
            saved = read_json(original)
            if saved["batch"] != key or original.name != f"{unit:02}.json":
                raise ValueError("local unit does not belong to declared batch")
            for row in saved["rows"]:
                generation = row["generation"]
                position = generation["position"]
                expected_id = f"{key}-{unit:02}-{position+1:02}"
                if (type(position) is not int or not 0 <= position < 5 or row["id"] != expected_id
                        or row["split"] != spec["split"] or generation["model"] != model
                        or generation["batch"] != key or generation["unit"] != unit
                        or row["message_sha256"] != identity(row["messages"])):
                    raise ValueError("local original candidate metadata differs")
                if "multiturn" in spec and (len(row["messages"]) > 2) != spec["multiturn"]:
                    raise ValueError("supplemental candidate turn count differs from its batch plan")
                fields = ("q", "a", "q2", "a2")[:len(row["messages"])]
                messages = [m["content"] for m in row["messages"]]
                responses = [read_json(verified_path(ref)) for ref in attempts[expected_id]]
                for response in responses:
                    try:
                        decoded = json.loads(response["content"])
                        text = [decoded[k].strip() for k in fields]
                    except (ValueError, KeyError, TypeError, AttributeError):
                        continue
                    if text == messages and response["model"] == weight_ref["path"]:
                        break
                else:
                    raise ValueError(f"{expected_id}: messages/model differ from original inference attempts")
                rows.append((expected_id, row))
    else:
        raise ValueError("unsupported generation source")
    allowed_splits(receipt, model)
    bound = [bind_candidate(row, rid, spec, model, receipt) for rid, row in rows]
    if len({r["id"] for r in bound}) != len(bound):
        raise ValueError("duplicate original candidate ID")
    return key, bound


def verify_candidates(source, batch_refs):
    expected, batches = {}, set()
    weights = set()
    for ref in batch_refs:
        batch, rows = replay_batch(verified_path(ref), verified_weights=weights)
        if batch in batches:
            raise ValueError(f"duplicate original batch: {batch}")
        batches.add(batch)
        expected.update((row["id"], row) for row in rows)
    if not batches:
        raise ValueError("independent original batch manifests are required")
    loaded = list(records(source))
    ids = set()
    for row in loaded:
        rid = row["id"]
        if rid in ids or expected.get(rid) != row:
            raise ValueError(f"{rid}: candidate differs from original batch or authorization")
        ids.add(rid)
    if ids != expected.keys():
        raise ValueError("collection does not cover the original candidate population")
    return loaded
