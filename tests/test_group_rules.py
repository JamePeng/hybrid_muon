import copy
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from hybrid_muon import HybridMuonAdamW, inspect_model


def example(name):
    return json.loads((Path(__file__).resolve().parents[1] / "examples" / name).read_bytes())


def groups(optimizer):
    return {g["name"]: g for g in optimizer.param_groups}


class GroupRuleTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.Module()
        block = nn.Module()
        self.model.model = nn.Module()
        self.model.model.layers = nn.ModuleList([block])
        block.linear_attn = nn.Module()
        for name in ("in_proj_qkv", "in_proj_z", "out_proj", "in_proj_a", "in_proj_b"):
            setattr(block.linear_attn, name, nn.Linear(4, 3, bias=False))
        block.linear_attn.conv1d = nn.Conv1d(3, 3, 4, groups=3)
        self.model.embed_tokens = nn.Embedding(8, 4)
        self.model.lm_head = nn.Linear(4, 8, bias=False)
        self.model.lm_head.weight = self.model.embed_tokens.weight
        self.model.mtp = nn.Module()
        self.model.mtp.layers = nn.ModuleList([nn.Module()])
        self.model.mtp.layers[0].self_attn = nn.ModuleDict({"q_proj": nn.Linear(4, 4, bias=False)})
        self.model.mtp.fc = nn.Linear(8, 4, bias=False)
        self.model.mtp.norm = nn.LayerNorm(4)

    def test_default_groups_and_live_report(self):
        opt = HybridMuonAdamW(self.model)
        self.assertEqual(
            opt.state_dict(), HybridMuonAdamW(self.model, **example("default.json")).state_dict()
        )
        prefix = "model.layers.0.linear_attn."
        expected = {
            "muon": [prefix + n + ".weight" for n in ("in_proj_qkv", "in_proj_z", "out_proj")]
            + ["mtp.layers.0.self_attn.q_proj.weight"],
            "adamw_decay": [prefix + n + ".weight" for n in ("in_proj_a", "in_proj_b", "conv1d")]
            + ["mtp.fc.weight"],
            "adamw_no_decay": [
                prefix + "conv1d.bias",
                "embed_tokens.weight",
                "mtp.norm.weight",
                "mtp.norm.bias",
            ],
        }
        report = inspect_model(self.model, verbose=True)
        actual = groups(opt)
        for name, params in expected.items():
            self.assertCountEqual(actual[name]["param_names"], params)
            for param in params:
                self.assertEqual(report.count(param), 1)
        self.assertCountEqual(
            [id(p) for g in opt.param_groups for p in g["params"]], map(id, self.model.parameters())
        )

    def test_projection_list_and_explicit_only_mode(self):
        opt = HybridMuonAdamW(self.model, muon_projections=["linear_attn.out_proj"])
        self.assertEqual(groups(opt)["muon"]["param_names"], ["model.layers.0.linear_attn.out_proj.weight"])
        options = {
            "muon_projections": [],
            "group_rules": [
                {"name": "only", "kind": "muon", "match": "mtp.fc.weight"},
                {"name": "biases", "kind": "adamw_no_decay", "match": "*.bias", "lr": 1e-6},
            ],
        }
        assigned = groups(HybridMuonAdamW(self.model, **options))
        self.assertNotIn("muon", assigned)
        self.assertEqual(assigned["only"]["param_names"], ["mtp.fc.weight"])
        self.assertEqual(assigned["biases"]["weight_decay"], 0)
        self.model.mtp.fc.requires_grad_(False)
        report = inspect_model(self.model, **options)
        self.assertIn("including 1 matching Muon projections", report)
        self.assertIn("No trainable Muon", report)
        with self.assertRaisesRegex(ValueError, "No trainable"):
            HybridMuonAdamW(self.model, **options)

    def test_invalid_rules(self):
        rule = {"name": "custom", "kind": "muon", "match": "mtp.fc.weight"}
        for rules in (
            [dict(rule, name="muon")],
            [dict(rule, kind="typo")],
            [dict(rule, lr=float("nan"))],
            [dict(rule, weight_decay=-1)],
            [dict(rule, kind="adamw_no_decay", weight_decay=0.1)],
            [dict(rule, match="*.bias")],
            [dict(rule, match=["mtp.fc.weight", "missing.weight"])],
            [dict(rule, lern_rate=0.1)],
            [rule, dict(rule, name="other")],
            [dict(rule, match="*.weight"), dict(rule, name="other", match="mtp.*.weight")],
        ):
            for fn in (HybridMuonAdamW, inspect_model):
                with self.subTest(rules=rules, fn=fn), self.assertRaises(ValueError):
                    fn(self.model, group_rules=rules)

    def test_qwen_watch_preserves_default_updates(self):
        watch = ["0.linear_attn.out_proj", "31.self_attn.o_proj", "31.mlp.down_proj"]
        for prefix in ("model", "model.language_model"):
            with self.subTest(prefix=prefix):
                names = [f"{prefix}.layers.{p}.weight" for p in watch]
                controls = [f"{prefix}.layers.30.mlp.down_proj.weight", "mtp.layers.0.mlp.down_proj.weight"]
                params = {n: nn.Parameter(torch.ones(3, 2)) for n in names + controls}
                model = SimpleNamespace(named_parameters=params.items)
                baseline = copy.deepcopy(params)
                ref = HybridMuonAdamW(SimpleNamespace(named_parameters=baseline.items))
                opt = HybridMuonAdamW(model, **example("qwen3.5-4b-watch.json"))
                assigned = groups(opt)
                self.assertCountEqual(assigned["watch"]["param_names"], names)
                self.assertEqual(assigned["watch"]["kind"], "muon")
                self.assertCountEqual(assigned["muon"]["param_names"], controls)
                for step in range(2):
                    for i, (name, p) in enumerate(params.items()):
                        p.grad = torch.arange(6.0).reshape_as(p) + i + step
                        baseline[name].grad = p.grad.clone()
                    opt.step()
                    ref.step()
                    torch.testing.assert_close(params, baseline, rtol=0, atol=0)
