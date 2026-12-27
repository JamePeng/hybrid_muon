"""Read-only parameter grouping reports for live models and local checkpoints."""

import json
import math
from pathlib import Path

from .optimizer import HybridMuonAdamW


def _report(title, entries, verbose, options):
    tensors = {name: (shape, trainable) for name, shape, trainable in entries}
    groups, frozen, frozen_muon = HybridMuonAdamW._plan(tensors, **options)
    total = sum(math.prod(shape) for shape, trainable in tensors.values() if trainable)
    labels = [
        g["name"] if g["name"] == g["kind"] else f"{g['name']} ({g['kind']})"
        for g in groups.values()
    ]
    width = max(15, *map(len, labels))
    lr_title = "Base LR" if options else "Default LR"
    lines = [title, f"{'Group':{width}} Tensors       Parameters    Share {lr_title:>12}    Decay"]
    muon_names = []
    for group, label in zip(groups.values(), labels):
        names = group["param_names"]
        size = sum(math.prod(tensors[name][0]) for name in names)
        share = size / total if total else 0
        lines.append(
            f"{label:{width}} {len(names):7} {size:16,} {share:7.2%} "
            f"{group['lr']:12g} {group['weight_decay']:8g}"
        )
        show_all = verbose or (group["name"] != group["kind"] and len(names) <= 8)
        for name in (names if show_all else names[:2]):
            lines.append(f"  {name}  {tuple(tensors[name][0])}")
        if group["kind"] == "muon":
            muon_names.extend(names)
    if frozen:
        lines.append(f"Skipped {frozen} frozen tensors, including {frozen_muon} matching Muon projections.")
    if not muon_names:
        lines.append("No trainable Muon projections. Check frozen weights, tensor ranks and projection names.")
    fused_names = {"qkv", "qkv_proj", "query_key_value", "c_attn"}
    fused = [
        name for name in groups["adamw_decay"]["param_names"]
        if len(tensors[name][0]) == 2 and fused_names.intersection(name.lower().split("."))
    ]
    if fused:
        lines.append(f"Review {len(fused)} possible fused projection(s), e.g. {fused[0]}. "
                     "Their names do not match the Muon rules; they use AdamW with decay.")
    mtp = sum("mtp" in name.split(".") for name in muon_names)
    if mtp:
        lines.append(f"MTP: {mtp} matching projections. For MTP training, inspect the model with its head attached.")
    return "\n".join(lines)


def inspect_model(model, *, verbose=False, **options):
    """Preview live groups with the same keyword options as HybridMuonAdamW."""
    tensors = ((name, p.shape, p.requires_grad) for name, p in model.named_parameters())
    return _report(f"Model: {type(model).__name__} (shared parameters counted once)", tensors, verbose, options)


def _checkpoint_entries(directory):
    """Yield names and their open shard. Consume each entry before advancing."""
    from safetensors import SafetensorError, safe_open

    index = directory / "model.safetensors.index.json"
    shards = {}
    if index.is_file():
        weights = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        if not isinstance(weights, dict) or not weights:
            raise ValueError(f"Missing tensor entries in {index}")
        for name, filename in weights.items():
            shard = (directory / filename).resolve()
            if not shard.is_relative_to(directory.resolve()):
                raise ValueError(f"Shard outside checkpoint directory: {filename}")
            shards.setdefault(shard, []).append(name)
    else:
        shards[directory / "model.safetensors"] = None

    for path, names in shards.items():
        try:
            with safe_open(str(path), framework="pt", device="cpu") as shard:
                keys = shard.keys()
                if names is not None:
                    missing = set(names).difference(keys)
                    if missing:
                        raise ValueError(f"{path}: missing indexed tensor {min(missing)}")
                for name in sorted(keys if names is None else names):
                    yield name, shard
        except SafetensorError as exc:
            raise ValueError(f"{path}: {exc}") from exc


def _checkpoint_shapes(directory):
    for name, shard in _checkpoint_entries(directory):
        yield name, shard.get_slice(name).get_shape(), True


def inspect_checkpoint(directory, *, verbose=False, **options):
    """Preview stored tensors with the same keyword options as HybridMuonAdamW."""
    path = Path(directory)
    title = f"Checkpoint: {path.name} (stored tensors; assumes all trainable)"
    return _report(title, _checkpoint_shapes(path), verbose, options)
