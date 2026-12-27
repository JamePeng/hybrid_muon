import copy
import io
import tempfile
import unittest
from pathlib import Path

import torch

from hybrid_muon import HybridMuonAdamW, inspect_model
from hybrid_muon.optimizer import MUON_CONFIG, zeropower_via_newtonschulz5


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.model.layers[0].mlp = torch.nn.Module()
        self.model.layers[0].mlp.up_proj = torch.nn.Linear(4, 3)
        self.model.layers[0].mlp.down_proj = torch.nn.Linear(3, 4)

    def forward(self, x):
        layer = self.model.layers[0].mlp
        return layer.down_proj(torch.tanh(layer.up_proj(x)))


def ddp_worker(rank, store):
    from datetime import timedelta

    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        init_method=Path(store).as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        torch.manual_seed(41)
        model = Probe()
        reference = copy.deepcopy(model)
        ddp = torch.nn.parallel.DistributedDataParallel(model)
        opt = HybridMuonAdamW(model)
        refopt = HybridMuonAdamW(reference)
        batch = torch.tensor([[1.0] * 4, [2.0] * 4])
        for _ in range(3):
            opt.zero_grad()
            refopt.zero_grad()
            ddp(batch[rank : rank + 1]).square().mean().backward()
            reference(batch).square().mean().backward()
            opt.step()
            refopt.step()
            for p, q in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-7)
                gathered = [torch.empty_like(p) for _ in range(2)]
                torch.distributed.all_gather(gathered, p.detach())
                torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
    finally:
        torch.distributed.destroy_process_group()


class OptimizerTests(unittest.TestCase):
    @unittest.skipUnless(torch.distributed.is_gloo_available(), "Gloo unavailable")
    def test_two_process_ddp(self):
        with tempfile.TemporaryDirectory() as tmp:
            torch.multiprocessing.spawn(ddp_worker, args=(str(Path(tmp) / "store"),), nprocs=2, join=True)

    def test_update_modes(self):
        for mode in ("native", "paper"):
            with self.subTest(mode=mode):
                cfg = dict(MUON_CONFIG, scale_mode=mode, update_multiplier=1.7)
                model = Probe()
                opt = HybridMuonAdamW(model, cfg)
                p = model.model.layers[0].mlp.down_proj.weight
                grad = torch.ones_like(p)
                p.grad = grad.clone()
                momentum = torch.zeros_like(p).lerp_(grad, 1 - cfg["momentum"])
                update = zeropower_via_newtonschulz5(grad.lerp(momentum, cfg["momentum"]), cfg["ns_steps"])
                if mode == "native":
                    update = update * (4 / 3) ** 0.5
                else:
                    update = update.float() * (cfg["paper_scale"] * 2)
                expected = p.detach().mul(1 - cfg["lr"] * cfg["weight_decay"])
                expected.add_(update.float() * cfg["update_multiplier"], alpha=-cfg["lr"])
                opt.step()
                torch.testing.assert_close(p, expected, rtol=0, atol=0)
                torch.testing.assert_close(p.grad, grad, rtol=0, atol=0)

    def test_custom_groups_scheduler_and_resume(self):
        model = Probe()
        rules = [
            {"name": "up", "kind": "adamw_decay", "match": "model.layers.0.mlp.up_proj.weight", "lr": 0.004},
            {
                "name": "mlp",
                "kind": "muon",
                "match": "model.layers.*.mlp.*.weight",
                "lr": 0.002,
                "weight_decay": 0,
            },
        ]
        options = {"group_rules": rules, "adamw_weight_decay": 0.02}
        report = inspect_model(model, **options)
        self.assertRegex(report, r"mlp \(muon\)\s+1\s+12\s+\S+\s+0.002\s+0\n")
        self.assertRegex(report, r"up \(adamw_decay\)\s+1\s+12\s+\S+\s+0.004\s+0.02")

        def setup(m):
            opt = HybridMuonAdamW(m, **options)
            return opt, torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)

        opt, scheduler = setup(model)
        mlp = model.model.layers[0].mlp
        ref = copy.deepcopy(mlp.up_proj.weight)
        adam = torch.optim.AdamW([ref], lr=0.004, weight_decay=0.02, betas=(0.9, 0.95))
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        ref.grad = torch.ones_like(ref)
        opt.step()
        adam.step()
        scheduler.step()
        self.assertIn("momentum_buffer", opt.state[mlp.down_proj.weight])
        self.assertEqual(
            {g["name"]: g["lr"] for g in opt.param_groups},
            {"adamw_no_decay": 7.5e-6, "up": 0.002, "mlp": 0.001},
        )

        checkpoint = io.BytesIO()
        torch.save((opt.state_dict(), scheduler.state_dict()), checkpoint)
        checkpoint.seek(0)
        state, schedule = torch.load(checkpoint, weights_only=True)
        restored = copy.deepcopy(model)
        resumed, resumed_scheduler = setup(restored)
        resumed.load_state_dict(state)
        resumed_scheduler.load_state_dict(schedule)
        self.assertIs(resumed.adamw.state, resumed.state)
        for p in [*model.parameters(), *restored.parameters(), ref]:
            p.grad = torch.full_like(p, 0.3)
        adam.param_groups[0]["lr"] *= 0.5
        adam.step()
        for optimizer, sched in ((opt, scheduler), (resumed, resumed_scheduler)):
            optimizer.step()
            sched.step()
        torch.testing.assert_close(mlp.up_proj.weight, ref, rtol=0, atol=0)
        torch.testing.assert_close(model.state_dict(), restored.state_dict(), rtol=0, atol=0)
        self.assertEqual(scheduler.get_last_lr(), resumed_scheduler.get_last_lr())
        opt.zero_grad(set_to_none=True)
        opt.step()
        torch.testing.assert_close(model.state_dict(), restored.state_dict(), rtol=0, atol=0)

    def test_legacy_state_and_group_mismatch(self):
        opt = HybridMuonAdamW(Probe())
        saved = opt.state_dict()
        for group in saved["param_groups"]:
            del group["kind"]
        opt.load_state_dict(saved)
        self.assertTrue(all(g["name"] == g["kind"] for g in opt.param_groups))
        reversed_names = opt.param_groups[0]["param_names"][::-1]
        for key, value in (("param_names", reversed_names), ("kind", "adamw_decay")):
            saved = opt.state_dict()
            saved["param_groups"][0][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "do not match"):
                opt.load_state_dict(saved)
