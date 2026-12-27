# Changelog

## Unreleased

- Replaced the old Qwen3.5-4B AdamW override example with an optional [watch group](examples/qwen3.5-4b-watch.json). The [single-step study](docs/benchmarks/qwen3.5-4b/README.md) explains the three projections selected for inspection. Default rates and routing are unchanged.
- Added experimental CPU screening of default Muon projections with `analyze_checkpoint` and `python -m hybrid_muon analyze`. Export a full weight ranking with `--report` and optional AdamW candidates for manual review with `--output`.

## 0.2.0 (2026-12-27)

- `HybridMuonAdamW(model)` uses the original 0.1.x grouping by default. Set `muon_projections` to replace the default projection list or use `group_rules` to create named Muon and AdamW groups with independent learning rates and weight decay.
- Exact parameter names take precedence over wildcard patterns. Training and inspection reject unmatched `group_rules` selectors, conflicting assignments at the same priority and non-matrix Muon targets.
- Import `inspect_checkpoint` directly from `hybrid_muon`. Both `inspect_model` and `inspect_checkpoint` accept the optimizer's grouping options and report each group's base learning rate and weight decay. Use `inspect --config <file.json>` to preview the same settings from the CLI.
- Added JSON examples for [default grouping](examples/default.json) and optional per-layer AdamW overrides.
- Resume 0.1.x optimizer checkpoints with the original grouping. Loading checks group names, optimizer kinds, parameter assignments and order. Create a fresh optimizer when switching groups.

## 0.1.1 (2026-11-21)

- Preview parameter groups before training with `inspect_model(model)`, or inspect a local safetensors checkpoint with `python -m hybrid_muon inspect <directory>`. Both reports use the optimizer's grouping rules and show tensor counts, parameter shares, default learning rates, and weight decay. Use verbose mode to list every grouped tensor and its shape.
- Added inspection commands and sample output for Qwen3-4B-Thinking-2507, Qwen3.5-4B, and Qwen3.8-27B to the English and Simplified Chinese READMEs.

## 0.1.0 (2026-11-20)

- Introduced `HybridMuonAdamW` for dense Qwen-style models. It applies Muon to selected projection matrices and AdamW to the remaining trainable parameters, with separate learning rates and weight decay settings.
- Documented parameter grouping, checkpointing, and training with PyTorch DDP, TRL, and DeepSpeed.
