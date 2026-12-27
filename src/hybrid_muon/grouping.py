"""Resolve named parameter groups for both training and inspection."""

import math
from fnmatch import fnmatchcase
from numbers import Real


def _nonnegative(value):
    return (
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
    )


def projection_suffixes(projections):
    if not isinstance(projections, (list, tuple)):
        raise TypeError("muon_projections must be a list of module names")
    for projection in projections:
        if not isinstance(projection, str) or not all(
            part.isidentifier() for part in projection.split(".")
        ):
            raise ValueError(f"Invalid Muon projection: {projection!r}")
        if projection.endswith(".weight"):
            raise ValueError("Use module names in muon_projections, e.g. 'mlp.gate_proj'")
    return tuple(f".{projection}.weight" for projection in projections)


def _matching_names(pattern, names, is_glob):
    # Qwen exposes the same decoder with or without the language_model wrapper.
    if not is_glob:
        if pattern in names:
            yield pattern
        elif pattern.startswith("model.layers."):
            wrapped = pattern.replace("model.", "model.language_model.", 1)
            if wrapped in names:
                yield wrapped
        return
    for name in names:
        alias = name.replace("model.language_model.layers.", "model.layers.", 1)
        if fnmatchcase(name, pattern) or (name != alias and fnmatchcase(alias, pattern)):
            yield name


def _custom_group(rule, groups):
    if not isinstance(rule, dict) or not {"name", "kind", "match"} <= rule.keys():
        raise ValueError("Each group rule requires name, kind and match")
    unknown = rule.keys() - {"name", "kind", "match", "lr", "weight_decay"}
    if unknown:
        raise ValueError(f"Unknown group rule options: {sorted(unknown)}")
    label, kind = rule["name"], rule["kind"]
    if not isinstance(label, str) or not label.strip() or label in groups:
        raise ValueError(f"Invalid or duplicate group name: {label!r}")
    if kind not in ("muon", "adamw_decay", "adamw_no_decay"):
        raise ValueError(f"Unknown optimizer kind for {label}: {kind!r}")
    group = dict(groups[kind], name=label, param_names=[])
    for key in ("lr", "weight_decay"):
        if key in rule:
            if not _nonnegative(rule[key]):
                raise ValueError(f"Invalid {key} for group {label}")
            group[key] = rule[key]
    if kind == "adamw_no_decay" and group["weight_decay"] != 0:
        raise ValueError(f"Group {label} requires zero weight decay")
    return group


def _resolve_rules(rules, names, groups):
    if not isinstance(rules, (list, tuple)):
        raise TypeError("group_rules must be a list")
    exact = {}
    wildcard = {}
    for rule in rules:
        group = _custom_group(rule, groups)
        label = group["name"]
        groups[label] = group
        patterns = rule["match"]
        if isinstance(patterns, str):
            patterns = [patterns]
        if not isinstance(patterns, (list, tuple)) or not patterns:
            raise ValueError(f"Group {label} requires a parameter name or list of patterns")
        for pattern in patterns:
            if not isinstance(pattern, str) or not pattern:
                raise ValueError(f"Invalid parameter pattern in group {label}")
            is_glob = any(c in pattern for c in "*?[")
            assignments = wildcard if is_glob else exact
            matches = list(_matching_names(pattern, names, is_glob))
            if not matches:
                raise ValueError(f"Group {label} matched no parameter for {pattern!r}")
            for name in matches:
                previous = assignments.setdefault(name, label)
                if previous != label:
                    raise ValueError(f"Conflicting groups for {name}: {previous}, {label}")
    return {**wildcard, **exact}


def plan_groups(tensors, classify, muon, adamw_lr, adamw_weight_decay, group_rules):
    """Plan groups in model order. Keep empty groups for the inspection report."""
    if not _nonnegative(adamw_lr) or not _nonnegative(adamw_weight_decay):
        raise ValueError("AdamW learning rate and weight decay must be finite and nonnegative")
    settings = {
        "muon": muon,
        "adamw_decay": {"lr": adamw_lr, "weight_decay": adamw_weight_decay},
        "adamw_no_decay": {"lr": adamw_lr, "weight_decay": 0.0},
    }
    groups = {kind: dict(name=kind, kind=kind, param_names=[], **cfg) for kind, cfg in settings.items()}
    overrides = _resolve_rules(group_rules, tensors.keys(), groups)
    frozen = frozen_muon = 0
    for name, (shape, trainable) in tensors.items():
        label = overrides.get(name) or classify(name, len(shape))
        group = groups[label]
        if not trainable:
            frozen += 1
            frozen_muon += group["kind"] == "muon"
            continue
        if group["kind"] == "muon" and len(shape) != 2:
            raise ValueError(
                f"Muon group {label} requires a 2D matrix: {name} has shape {tuple(shape)}"
            )
        group["param_names"].append(name)
    return groups, frozen, frozen_muon
