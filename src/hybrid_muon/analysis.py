"""Static screening of default Muon projections using checkpoint weights only."""

import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

import torch

from .inspection import _checkpoint_entries
from .optimizer import HybridMuonAdamW

_METRICS = ("relative_step", "spectral_concentration", "weak_row_exposure")
_MIN_PEERS = 4
_THRESHOLD = 3.0


def _spectral_norm(weight):
    # Independent local starts keep the result independent of shard order and training RNG.
    generator = torch.Generator(device="cpu").manual_seed(0)
    vectors = torch.randn(weight.shape[1], 4, generator=generator, dtype=torch.float32, device="cpu")
    for _ in range(12):
        left = torch.nn.functional.normalize(weight @ vectors, dim=0)
        vectors = torch.nn.functional.normalize(weight.mT @ left, dim=0)
    return (weight @ vectors).norm(dim=0).max().item()


def _measure(name, weight):
    rows, cols = weight.shape
    if not weight.is_floating_point() or not rows or not cols:
        raise ValueError(f"Expected a nonempty floating-point matrix for {name}")
    weight = weight.float()
    row_norms = weight.norm(dim=1)
    frobenius = row_norms.norm().item()
    if not math.isfinite(frobenius) or frobenius == 0:
        raise ValueError(f"Cannot score {name} with zero or non-finite norm")
    sigma = _spectral_norm(weight)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"Cannot estimate the spectral norm of {name}")
    weak_row = torch.quantile(row_norms, 0.1).item()
    return {
        "name": name,
        "shape": [rows, cols],
        "weight_rms": frobenius / math.sqrt(rows * cols),
        "spectral_norm": sigma,
        "stable_rank": (frobenius / sigma) ** 2,
        # A full-rank polar update with native scaling has Frobenius norm sqrt(rows).
        "relative_step": math.sqrt(rows) / frobenius,
        "spectral_concentration": math.sqrt(min(rows, cols)) * sigma / frobenius,
        "weak_row_exposure": frobenius / math.sqrt(rows) / max(weak_row, 1e-12),
    }


def _rank(records):
    families = defaultdict(list)
    for record in records:
        path = re.sub(r"\.layers\.\d+\.", ".layers.*.", record["name"], count=1)
        families[path, tuple(record["shape"])].append(record)

    ranked = []
    unscored = []
    for peers in families.values():
        for record in peers:
            record["peer_count"] = len(peers)
        if len(peers) < _MIN_PEERS:
            unscored.extend(peers)
            continue
        for metric in _METRICS:
            values = [math.log(record[metric]) for record in peers]
            center = median(values)
            scale = max(1.4826 * median(abs(v - center) for v in values), 1e-6)
            for record, value in zip(peers, values):
                record[metric + "_z"] = (value - center) / scale
        for record in peers:
            record["score"] = median(record[key + "_z"] for key in _METRICS)
            record["flagged"] = record["score"] >= _THRESHOLD
        peers.sort(key=lambda item: (-item["score"], item["name"]))
        for position, record in enumerate(peers, 1):
            record["peer_rank"] = position
        ranked.extend(peers)
    ranked.sort(key=lambda item: (-item["score"], item["name"]))
    for position, record in enumerate(ranked, 1):
        record["rank"] = position
    return ranked, sorted(unscored, key=lambda item: item["name"])


@torch.no_grad()
def analyze_checkpoint(directory, *, prefix=""):
    """Rank static weight outliers on CPU. No labels or optimizer overrides are used."""
    path = Path(directory)
    records = []
    for name, shard in _checkpoint_entries(path):
        if not name.startswith(prefix):
            continue
        ndim = len(shard.get_slice(name).get_shape())
        if HybridMuonAdamW.parameter_group(name, ndim) == "muon":
            records.append(_measure(name, shard.get_tensor(name)))
    if not records:
        raise ValueError(f"No default Muon projections matched prefix {prefix!r}")
    ranked, unscored = _rank(records)
    return {
        "checkpoint": path.name,
        "prefix": prefix,
        "method": "static-weight-outliers-v1",
        "threshold": _THRESHOLD,
        "min_peers": _MIN_PEERS,
        "ranked": ranked,
        "unscored": unscored,
    }


def suggested_config(report):
    """Return an optional 0.2.0 AdamW override for review before training."""
    matches = [
        row["name"].replace("model.language_model.layers.", "model.layers.", 1)
        for row in report["ranked"] if row["flagged"]
    ]
    rules = []
    if matches:
        rules.append({"name": "review_candidates", "kind": "adamw_decay", "match": matches})
    return {"group_rules": rules}
