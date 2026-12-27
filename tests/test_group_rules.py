import copy
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from hybrid_muon import HybridMuonAdamW, inspect_model


def make_model():
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.Module() for _ in range(2)])
    for layer in model.model.layers:
        layer.mlp = nn.Module()
        layer.mlp.gate_proj = nn.Linear(3, 4)
        layer.mlp.up_proj = nn.Linear(3, 4, bias=False)
    model.extra = nn.Linear(4, 3, bias=False)
    return model


class GroupRuleTests(unittest.TestCase):
    def test_exact_override_beats_pattern_and_rates_reach_both_optimizers(self):
        model = make_model()
        options = {
            "muon_projections": ["mlp.gate_proj"],
            "group_rules": [
                {
                    "name": "last",
                    "kind": "adamw_decay",
                    "lr": 0.004,
                    "match": "model.layers.1.mlp.gate_proj.weight",
                },
                {
                    "name": "gates",
                    "kind": "muon",
                    "lr": 0.002,
                    "weight_decay": 0,
                    "match": "model.layers.*.mlp.gate_proj.weight",
                },
                {"name": "custom", "kind": "muon", "match": "extra.weight"},
            ],
            "muon_config": {"lr": 0.003},
            "adamw_lr": 0.001,
            "adamw_weight_decay": 0.02,
        }
        opt = HybridMuonAdamW(model, **options)
        groups = {g["name"]: g for g in opt.param_groups}
        self.assertEqual(groups["gates"]["param_names"], ["model.layers.0.mlp.gate_proj.weight"])
        self.assertEqual(groups["last"]["param_names"], ["model.layers.1.mlp.gate_proj.weight"])
        self.assertEqual(len(groups["adamw_decay"]["params"]), 2)
        self.assertEqual(groups["custom"]["lr"], 0.003)
        self.assertEqual(groups["last"]["weight_decay"], 0.02)
        self.assertEqual(groups["adamw_decay"]["lr"], 0.001)
        report = inspect_model(model, verbose=True, **options)
        self.assertRegex(report, r"gates \(muon\)\s+1\s+12\s+\S+\s+0.002\s+0\n")
        self.assertRegex(report, r"last \(adamw_decay\)\s+1\s+12\s+\S+\s+0.004\s+0.02")
        for name, p in model.named_parameters():
            self.assertEqual(report.count(name), 1)
            p.grad = torch.ones_like(p)
        gate = groups["gates"]["params"][0]
        last = groups["last"]["params"][0]
        ref = nn.Parameter(last.detach().clone())
        adam = torch.optim.AdamW([ref], lr=0.004, weight_decay=0.02, betas=(0.9, 0.95))
        ref.grad = last.grad.clone()
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 0.5**step)
        for _ in range(2):
            opt.step()
            adam.step()
            torch.testing.assert_close(last, ref, rtol=0, atol=0)
            scheduler.step()
            adam.param_groups[0]["lr"] *= 0.5
        self.assertIn("momentum_buffer", opt.state[gate])
        self.assertEqual(groups["gates"]["lr"], 0.0005)
        self.assertEqual(groups["last"]["lr"], 0.001)
        restored = copy.deepcopy(model)
        resumed = HybridMuonAdamW(restored, **options)
        resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
        for p in restored.parameters():
            p.grad = torch.ones_like(p)
        opt.step()
        resumed.step()
        for p, q in zip(model.parameters(), restored.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_projection_list_and_explicit_only_mode(self):
        model = make_model()
        opt = HybridMuonAdamW(model, muon_projections=["mlp.gate_proj"])
        self.assertEqual(
            opt.param_groups[0]["param_names"],
            ["model.layers.0.mlp.gate_proj.weight", "model.layers.1.mlp.gate_proj.weight"],
        )
        options = {
            "muon_projections": [],
            "group_rules": [
                {"name": "only", "kind": "muon", "match": "extra.weight"},
                {"name": "biases", "kind": "adamw_no_decay", "match": "*.bias", "lr": 1e-6},
            ],
        }
        opt = HybridMuonAdamW(model, **options)
        groups = {g["name"]: g for g in opt.param_groups}
        self.assertEqual(groups["only"]["param_names"], ["extra.weight"])
        self.assertEqual(groups["biases"]["weight_decay"], 0)
        self.assertNotIn("muon", groups)
        model.extra.requires_grad_(False)
        self.assertIn("No trainable Muon", inspect_model(model, **options))
        with self.assertRaisesRegex(ValueError, "No trainable"):
            HybridMuonAdamW(model, **options)

    def test_invalid_rules_fail_in_both_paths(self):
        model = make_model()
        rule = {"name": "custom", "kind": "muon", "match": "extra.weight"}
        for rules in (
            [dict(rule, name="muon")],
            [dict(rule, kind="typo")],
            [dict(rule, lr=float("nan"))],
            [dict(rule, weight_decay=-1)],
            [dict(rule, kind="adamw_no_decay", weight_decay=0.1)],
            [dict(rule, match="*.bias")],
            [dict(rule, match=["extra.weight", "missing.weight"])],
            [dict(rule, lern_rate=0.1)],
            [rule, dict(rule, name="other")],
            [dict(rule, match="*.weight"), dict(rule, name="other", match="*gate_proj.*")],
        ):
            for fn in (HybridMuonAdamW, inspect_model):
                with self.subTest(rules=rules, fn=fn), self.assertRaises(ValueError):
                    fn(model, group_rules=rules)

    def test_resume_legacy_and_detect_changed_kind(self):
        model = make_model()
        opt = HybridMuonAdamW(model)
        legacy = opt.state_dict()
        for group in legacy["param_groups"]:
            del group["kind"]
        opt.load_state_dict(legacy)
        self.assertTrue(all(g["name"] == g["kind"] for g in opt.param_groups))
        rule = {"name": "custom", "kind": "muon", "match": "extra.weight"}
        saved = HybridMuonAdamW(model, group_rules=[rule]).state_dict()
        changed = HybridMuonAdamW(model, group_rules=[dict(rule, kind="adamw_no_decay")])
        with self.assertRaisesRegex(ValueError, "do not match"):
            changed.load_state_dict(saved)

    def test_default_example_matches_builtin_groups(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "default.json"
        options = json.loads(path.read_bytes())
        model = make_model()
        default = HybridMuonAdamW(model)
        configured = HybridMuonAdamW(model, **options)
        self.assertEqual(configured.state_dict(), default.state_dict())

    def test_qwen_recipe_scopes_six_overrides_to_text(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        defaults = json.loads((examples / "default.json").read_bytes())
        options = json.loads((examples / "qwen3.5-4b-sensitive.json").read_bytes())
        self.assertEqual({**options, "group_rules": []}, defaults)
        projections = {
            11: "self_attn.o_proj",
            15: "self_attn.o_proj",
            19: "mlp.down_proj",
            21: "linear_attn.out_proj",
            22: "mlp.down_proj",
            31: "self_attn.o_proj",
        }
        for prefix in ("model", "model.language_model"):
            expected = [f"{prefix}.layers.{i}.{suffix}.weight" for i, suffix in projections.items()]
            controls = [
                "mtp.layers.11.self_attn.o_proj.weight",
                f"{prefix}.layers.7.self_attn.o_proj.weight",
            ]
            params = {name: nn.Parameter(torch.zeros(2, 2)) for name in expected + controls}
            model = SimpleNamespace(named_parameters=params.items)
            opt = HybridMuonAdamW(model, **options)
            groups = {g["name"]: g for g in opt.param_groups}
            self.assertEqual(groups["muon"]["param_names"], controls)
            self.assertEqual(groups["sensitive"]["param_names"], expected)
            self.assertEqual(groups["sensitive"]["kind"], "adamw_decay")
            self.assertEqual(groups["sensitive"]["lr"], 1.5e-5)
            self.assertEqual(groups["muon"]["lr"], 5e-5)
