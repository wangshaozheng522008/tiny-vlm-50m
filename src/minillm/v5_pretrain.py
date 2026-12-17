"""Single-pass document-local causal updates for the V5 expansion."""

import fcntl
import json
import math
import random
import time
import shutil
from pathlib import Path

import numpy as np
import torch

from .assessment_io import read_json, records
from .checkpoint import atomic_torch_save, atomic_write
from .corpus_utils import file_info, identity
from .train import TrainingOptions, _train_step, lr_at, rng_state, set_rng_state
from .v5_sft_experiment import DEVICE, base_assets, gpu_probe, load_base

CONFIG = Path("configs/pilot-v5-language-pretrain-100m-t1200.json")
OLD = Path("artifacts/corpus/minillm-corpus-v5-language-10m-v1-reviewed-final")


def publish(path, data):
    atomic_write(
        path, lambda f: f.write(json.dumps(data, allow_nan=False, indent=2).encode())
    )


def windows(lengths, size):
    """Adjacent chunks share one context token and no targets."""
    offset = 0
    for n in lengths:
        for start in range(0, n - 1, size - 1):
            yield offset + start, min(size, n - start)
        offset += n


def batch(data, window):
    start, n = window
    ids = torch.tensor(data[start : start + n].astype(np.int64)).unsqueeze(0)
    if ids.numel() != n:
        raise ValueError("short read")
    return dict(input_ids=ids, labels=ids, attention_mask=torch.ones_like(ids))


def rate(cfg, step, steps):
    return lr_at(
        step,
        steps - 1,
        cfg["lr"],
        cfg["min_lr"],
        max(1, round(steps * cfg["warmup_ratio"])),
    )


def check_progress(history, plan, cfg):
    width = cfg["grad_accum"]
    total = math.ceil(len(plan) / width)
    seen = 0
    for i, row in enumerate(history):
        seen += sum(n - 1 for _, n in plan[i * width : (i + 1) * width])
        if (
            i >= total
            or row["step"] != i + 1
            or row["tokens"] != seen
            or row["lr"] != rate(cfg, i, total)
            or row["cursor"] != min(len(plan), (i + 1) * width)
        ):
            raise ValueError("invalid checkpoint progress")
    return seen


def restore(out, binding, model, optimizer, plan, cfg):
    receipt = read_json(out / "latest.json")
    if (
        receipt["slot"] not in (0, 1)
        or receipt["name"] != f"state-{receipt['slot']}.pt"
    ):
        raise ValueError("invalid checkpoint slot")
    path = out / receipt["name"]
    if file_info(path) != receipt["file"]:
        raise ValueError("checkpoint checksum mismatch")
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if state["binding"] != binding:
        raise ValueError("checkpoint binding mismatch")
    history = state["history"]
    if not history or receipt["step"] != len(history):
        raise ValueError("checkpoint step differs")
    check_progress(history, plan, cfg)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if any(
        optimizer.state[p]["step"].item() != len(history) for p in model.parameters()
    ):
        raise ValueError("AdamW step mismatch")
    if optimizer.param_groups[0]["lr"] != history[-1]["lr"]:
        raise ValueError("checkpoint learning rate differs")
    if not all(torch.isfinite(t).all() for t in state["model"].values()):
        raise ValueError("nonfinite checkpoint")
    set_rng_state(state["rng"])
    return history


def train(cfg, base, data, plan, out, binding, *, diagnostic, stage=None):
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    seed = cfg["seed"]
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model = load_base(base).train().to(DEVICE)
    model.gradient_checkpointing = cfg["grad_checkpointing"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        betas=(0.9, 0.95),
        weight_decay=cfg["weight_decay"],
    )
    opts = TrainingOptions(lr=cfg["lr"], grad_clip=cfg["grad_clip"])
    width = cfg["grad_accum"]
    steps = math.ceil(len(plan) / width)
    binding = dict(
        binding, config=file_info(CONFIG), plan=identity(plan), diagnostic=diagnostic
    )
    history = []
    # A complete stage can be durable before latest.json. Promote its exact state,
    # including AdamW and RNG, without repeating the optimizer update.
    pending = out / "pending.json"
    if stage and pending.exists():
        from .v5_sft_evaluation import _receipt

        item = read_json(pending)
        node = out / ("stage-" + str(item["stage"]))
        receipt = item["receipt"]
        if node.exists():
            manifest = _receipt(
                node, dict(binding=binding, stage=item["stage"], step=receipt["step"])
            )
            if manifest["files"]["state.pt"] != receipt["file"]:
                raise ValueError("pending stage state differs")
            latest = out / "latest.json"
            if not latest.exists() or read_json(latest)["step"] < receipt["step"]:
                publish(latest, receipt)
        pending.unlink()
    if (out / "latest.json").exists():
        history = restore(out, binding, model, optimizer, plan, cfg)
    seen = check_progress(history, plan, cfg)
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if not history and (out / "complete.json").exists():
        raise ValueError("completion without checkpoint")
    if stage and not history:
        initial = out / "initial.pt"
        atomic_torch_save(
            dict(
                binding=binding,
                history=[],
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                rng=rng_state(),
            ),
            initial,
        )
        stage(0, model, history, initial, binding)
    for i in range(len(history), steps):
        if shutil.disk_usage(out).free < 4_000_000_000:
            raise OSError("insufficient free space for checkpoints")
        start = time.monotonic()
        lr = rate(cfg, i, steps)
        optimizer.param_groups[0]["lr"] = lr
        group = plan[i * width : (i + 1) * width]
        result = _train_step(
            model,
            [batch(data, w) for w in group],
            optimizer,
            None,
            DEVICE,
            None,
            opts,
            lr,
        )
        if result.tokens != sum(n - 1 for _, n in group):
            raise ValueError("invalid target count")
        if (
            not torch.stack([p.detach().abs().amax() for p in model.parameters()])
            .isfinite()
            .all()
        ):
            raise ValueError("nonfinite weights")
        elapsed = time.monotonic() - start
        previous = seen
        seen += result.tokens
        history.append(
            dict(
                step=i + 1,
                cursor=min(len(plan), (i + 1) * width),
                tokens=seen,
                loss=result.loss_sum / result.tokens,
                grad_norm=result.grad_norm,
                lr=lr,
                seconds=elapsed,
                tokens_per_second=result.tokens / elapsed,
                peak_bytes=torch.cuda.max_memory_allocated()
                if DEVICE.type == "cuda"
                else 0,
            )
        )
        milestone = seen // cfg["stage_tokens"] > previous // cfg["stage_tokens"]
        if (i + 1) % 10 == 0:
            publish(
                out / "monitor.json",
                dict(history[-1], free_bytes=shutil.disk_usage(out).free),
            )
        if (i + 1) % cfg["save_every"] == 0 or milestone or i + 1 == steps:
            slot = (
                1 - read_json(out / "latest.json")["slot"]
                if (out / "latest.json").exists()
                else 0
            )
            path = out / f"state-{slot}.pt"
            atomic_torch_save(
                dict(
                    binding=binding,
                    history=history,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    rng=rng_state(),
                ),
                path,
            )
            receipt = dict(name=path.name, file=file_info(path), slot=slot, step=i + 1)
            if stage and milestone:
                publish(
                    pending, dict(stage=seen // cfg["stage_tokens"], receipt=receipt)
                )
                stage(seen // cfg["stage_tokens"], model, history, path, binding)
            publish(out / "latest.json", receipt)
            pending.unlink(missing_ok=True)
            publish(out / "history.json", history)
            print(history[-1], flush=True)
            if diagnostic:
                optimizer.state.clear()
                with torch.no_grad():
                    next(model.parameters()).zero_()
                history = restore(out, binding, model, optimizer, plan, cfg)
    check_progress(history, plan, cfg)
    publish(out / "history.json", history)
    publish(
        out / "complete.json",
        dict(
            binding=binding,
            steps=steps,
            tokens=seen,
            last=history[-1],
            training_seconds=sum(r["seconds"] for r in history),
            peak_bytes=max(r["peak_bytes"] for r in history),
        ),
    )


def campaign_settings():
    cfg = read_json(CONFIG)
    return dict(
        cfg,
        out="runs/v5-auto-100m",
        report="reports/v5-auto-100m",
        dataset="artifacts/v5-auto-100m",
    )


def diagnose():
    cfg = read_json(CONFIG)
    _, base, evidence = base_assets(cfg)
    report = Path(cfg["report"]) / "DIAGNOSTIC_ONLY"
    if not (report / "gpu-preflight").exists():
        gpu_probe(cfg, base, evidence, report)
    index, binary = OLD / "train.token-index.jsonl", OLD / "train.bin"
    data = np.memmap(binary, dtype="<u2", mode="r")
    plan = []
    offset = 0
    size = cfg["max_seq_len"]
    for row in records(index):
        n = row["tokens"]
        if row["language"] == "zh":
            plan.extend((offset + j, k) for j, k in windows([n], size) if k == size)
        offset += n
    random.Random(cfg["seed"]).shuffle(plan)
    count = cfg["diagnostic_steps"] * cfg["grad_accum"]
    if offset != len(data) or len(plan) < count:
        raise ValueError("diagnostic inventory mismatch")
    train(
        cfg,
        base,
        data,
        plan[:count],
        Path(cfg["out"]) / "DIAGNOSTIC_ONLY",
        dict(base=evidence, index=file_info(index), data=file_info(binary)),
        diagnostic=True,
    )
