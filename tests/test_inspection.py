import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from hybrid_muon import analyze_checkpoint, inspect_checkpoint
from hybrid_muon.__main__ import main
from hybrid_muon.analysis import _measure, _rank, suggested_config


def cli(*args):
    with patch("sys.argv", ["hybrid_muon", *map(str, args)]), redirect_stdout(io.StringIO()) as output:
        main()
    return output.getvalue().strip()


class AnalysisTests(unittest.TestCase):
    def test_identity_metrics_and_invalid_weights(self):
        rng = torch.random.get_rng_state()
        row = _measure("test", torch.eye(8))
        self.assertAlmostEqual(row["stable_rank"], 8, places=4)
        for key in ("relative_step", "spectral_concentration", "weak_row_exposure"):
            self.assertAlmostEqual(row[key], 1, places=5)
        torch.testing.assert_close(torch.random.get_rng_state(), rng)
        for value in (0.0, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "test"):
                _measure("test", torch.full((2, 3), value))

    def test_ties_and_small_peer_groups(self):
        rows = [_measure(f"model.layers.{i}.mlp.up_proj.weight", torch.eye(8)) for i in reversed(range(4))]
        rows.append(_measure("model.layers.4.mlp.up_proj.weight", torch.eye(4)))
        rows.append(_measure("mtp.layers.0.mlp.up_proj.weight", torch.eye(8)))
        ranked, skipped = _rank(rows)
        self.assertEqual(len(skipped), 2)
        self.assertEqual(ranked[0]["name"], "model.layers.0.mlp.up_proj.weight")
        self.assertTrue(all(row["score"] == 0 for row in ranked))
        self.assertEqual(suggested_config({"ranked": ranked}), {"group_rules": []})


@unittest.skipUnless(importlib.util.find_spec("safetensors"), "Optional checkpoint reader")
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "groups.json"
        self.index = self.root / "model.safetensors.index.json"

    def test_sharded_inspection_and_missing_tensor(self):
        from safetensors.torch import save_file

        weights = {}
        for i, name in enumerate(("mtp.layers.0.mlp.up_proj.weight", "model.layers.0.attn.qkv.weight")):
            weights[name] = f"weights-{i}.safetensors"
            save_file({name: torch.zeros(2, 3)}, self.root / weights[name])
        self.index.write_text(json.dumps({"weight_map": weights}))
        report = inspect_checkpoint(self.root)
        self.assertRegex(report, r"adamw_decay\s+1\s+6\s+50.00%")
        self.assertIn("MTP: 1 matching", report)
        self.assertIn("1 possible fused projection", report)

        rule = {"name": "fused", "kind": "muon", "match": "model.layers.*.attn.qkv.weight", "lr": 0.0001}
        options = {"muon_config": {"lr": 0.0003}, "group_rules": [rule]}
        self.config.write_text(json.dumps(options))
        report = cli("inspect", self.root, "--config", self.config, "--verbose")
        self.assertEqual(report, inspect_checkpoint(self.root, verbose=True, **options))
        self.assertRegex(report, r"fused \(muon\)\s+1\s+6\s+50.00%\s+0.0001")
        self.assertIn("0.0003", report)
        self.assertNotIn("possible fused", report)

        weights["missing.weight"] = "weights-0.safetensors"
        self.index.write_text(json.dumps({"weight_map": weights}))
        for reader in (inspect_checkpoint, analyze_checkpoint):
            with self.assertRaisesRegex(ValueError, "missing indexed tensor"):
                reader(self.root)

    def test_analyze_and_preview_candidates(self):
        from safetensors.torch import save_file

        prefix = "model.language_model.layers."
        weights = {f"{prefix}{i}.mlp.up_proj.weight": torch.eye(8) for i in range(5)}
        outlier = f"{prefix}2.mlp.up_proj.weight"
        weights[outlier][1:] *= 0.01
        weights["mtp.layers.0.mlp.up_proj.weight"] = torch.zeros(8, 8)
        weights[f"{prefix}0.mlp.up_proj.bias"] = torch.zeros(8)
        save_file(weights, self.root / "model.safetensors")
        report = self.root / "ranking.json"
        cli("analyze", self.root, "--prefix", prefix, "--report", report, "--output", self.config, "--top", 1)
        result = json.loads(report.read_bytes())
        self.assertEqual(result, analyze_checkpoint(self.root, prefix=prefix))
        self.assertEqual(len(result["ranked"]), 5)
        self.assertEqual(result["ranked"][0]["name"], outlier)
        options = json.loads(self.config.read_bytes())
        self.assertEqual(options["group_rules"][0]["match"], ["model.layers.2.mlp.up_proj.weight"])
        preview = inspect_checkpoint(self.root, **options)
        self.assertRegex(preview, r"review_candidates \(adamw_decay\)\s+1\s+64\s+")
        self.assertIn(outlier, preview)
        with self.assertRaisesRegex(ValueError, "No default Muon"):
            analyze_checkpoint(self.root, prefix="missing.")
