from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import shlex
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strategy import Strategy, build_strategy, register_strategy, validate_strategy_config
from examples.ssl_toy_demo import main, run


class StrategyTests(unittest.TestCase):
    def test_registry_and_invalid_config(self):
        class Custom(Strategy):
            def compute_loss(self, model, batch, *, generator=None):
                return model(batch["features"]).sum()
        register_strategy("test_custom_extensibility", Custom)
        self.assertIsInstance(build_strategy({"strategy": "test_custom_extensibility"}), Custom)
        for config in ({}, {"strategy": "nope"}, {"strategy": "cwola", "extra": 1},
                       {"strategy": "masked_pretrain", "strategy_args": []},
                       {"strategy": "masked_pretrain", "strategy_args": {"mask_ratio": 1}},
                       {"strategy": "cwola", "strategy_args": {"oops": 1}}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                build_strategy(config)
        with self.assertRaises(ValueError):
            register_strategy("cwola", Custom)
        with self.assertRaises(ValueError):
            build_strategy({"strategy": "masked_pretrain", "strategy_args": {"mask_ratio": 0.2}}, mask_ratio=0.3)

    def test_schema_checks_options_without_constructing(self):
        self.assertEqual(validate_strategy_config({"strategy": "supervised"}),
                         {"strategy": "supervised", "strategy_args": {}})
        for strategy, options in (
            ("supervised", {"criterion": "loss"}), ("supervised", {"task": True}),
            ("cwola", {"task": "classification"}),
            *(("masked_pretrain", {"mask_ratio": x}) for x in (0, 1, True, "0.25", None, float("nan"), float("inf"))),
        ):
            with self.subTest(strategy=strategy, options=options), self.assertRaisesRegex(ValueError, "strategy_args\\."):
                validate_strategy_config({"strategy": strategy, "strategy_args": options})

        class Configured(Strategy):
            def __init__(self, epochs):
                self.epochs = epochs

            def compute_loss(self, model, batch, *, generator=None):
                return model(batch["features"]).sum()

        register_strategy("test_configured", Configured, schema={"epochs": lambda v: type(v) is int and v > 0})
        cfg = {"strategy": "test_configured", "strategy_args": {"epochs": 2}}
        self.assertEqual(build_strategy(cfg).epochs, 2)
        with self.assertRaisesRegex(ValueError, "strategy_args.epochs"):
            validate_strategy_config({**cfg, "strategy_args": {"epochs": True}})

    def test_submission_validates_and_snapshots_payload(self):
        good = '{"strategy":"masked_pretrain","strategy_args":{"mask_ratio":0.3}}'
        invalid = [good.replace('0.3', v) for v in ('"0.3"', 'NaN', '1e400', 'true', '0.3,"mask_ratio":0.4')]
        invalid += ['{"strategy":"cwola"}', '{']
        with patch("examples.ssl_toy_demo.subprocess.run") as submit, redirect_stderr(io.StringIO()):
            for raw in invalid:
                with self.subTest(raw=raw), patch("sys.stdin", io.StringIO(raw)), self.assertRaises(SystemExit) as e:
                    main(["--submit", "-"])
                self.assertEqual(e.exception.code, 2)
            submit.assert_not_called()
            with patch("sys.stdin", io.StringIO(good)):
                main(["--check-config", "-"])
            submit.assert_not_called()
            with patch("sys.stdin", io.StringIO(good)):
                main(["--submit", "-"])
            submit.assert_called_once()
            cmd = submit.call_args.args[0]
            self.assertEqual(cmd[:2], ["sbatch", "--wrap"])
            self.assertEqual(json.loads(shlex.split(cmd[2])[2]), json.loads(good))

    def test_padding_loss_and_gradient_invariance(self):
        strategy = build_strategy({"strategy": "masked_pretrain"})
        model = torch.nn.Linear(3, 3)
        valid = torch.tensor([[True, True, False], [True, False, True]])
        x = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
        def calculate(features):
            model.zero_grad()
            loss = strategy.compute_loss(model, {"features": features, "valid_mask": valid}, generator=torch.Generator().manual_seed(3))
            loss.backward()
            return loss.detach().clone(), [p.grad.clone() for p in model.parameters()]
        loss, gradients = calculate(x)
        x[~valid] = float("nan")
        loss2, gradients2 = calculate(x)
        self.assertTrue(torch.equal(loss, loss2))
        for a, b in zip(gradients, gradients2):
            self.assertTrue(torch.equal(a, b))
        with self.assertRaises(ValueError):
            strategy.compute_loss(model, {"features": x, "valid_mask": torch.zeros_like(valid)})

    def test_torch_strategy_import_smoke(self):
        import subprocess
        subprocess.run([sys.executable, "-c", "import inspect, torch; from strategy.base import Strategy; from strategy import build_strategy; assert inspect.isabstract(Strategy); assert build_strategy({'strategy': 'cwola'})"],
                       cwd=Path(__file__).resolve().parents[1], check=True)

    def test_one_hot_dtypes(self):
        x = torch.tensor([[1., 2.], [-1., -2.]])
        model = torch.nn.Linear(2, 2)
        strategy = build_strategy({"strategy": "supervised"}, criterion=torch.nn.CrossEntropyLoss())
        expected = strategy.compute_loss(model, {"features": x, "targets": torch.tensor([0, 1])})
        for dtype in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.float32):
            with self.subTest(dtype=dtype):
                targets = torch.tensor([[1, 0], [0, 1]], dtype=dtype)
                self.assertTrue(torch.equal(expected, strategy.compute_loss(model, {"features": x, "targets": targets})))

    def test_narrow_class_indices_with_many_classes(self):
        x = torch.tensor([[1., 2.], [-1., -2.]])
        strategy = build_strategy({"strategy": "supervised"}, criterion=torch.nn.CrossEntropyLoss())
        for dtype, classes in ((torch.uint8, 256), (torch.int8, 128)):
            with self.subTest(dtype=dtype, classes=classes):
                model = torch.nn.Linear(2, classes)
                expected = strategy.compute_loss(model, {"features": x, "targets": torch.tensor([0, 1], dtype=torch.int64)})
                actual = strategy.compute_loss(model, {"features": x, "targets": torch.tensor([0, 1], dtype=dtype)})
                self.assertTrue(torch.equal(actual, expected))

    def test_supervised_and_cwola(self):
        x = torch.tensor([[1., 2.], [-1., -2.]])
        model = torch.nn.Linear(2, 2)
        supervised = build_strategy({"strategy": "supervised"}, criterion=torch.nn.CrossEntropyLoss())
        cwola = build_strategy({"strategy": "cwola"})
        target = torch.tensor([0, 1])
        self.assertTrue(torch.allclose(supervised.compute_loss(model, {"features": x, "targets": target}),
                                       cwola.compute_loss(model, {"features": x, "mixture": target})))
        for mixture in (torch.zeros(2, dtype=torch.long), torch.ones(2, dtype=torch.long)):
            with self.subTest(mixture=mixture), self.assertRaisesRegex(ValueError, "both mixtures"):
                cwola.compute_loss(model, {"features": x, "mixture": mixture})
        with self.assertRaises(ValueError):
            supervised.compute_loss(model, {"features": x, "targets": torch.tensor([[1., 1.], [0., 1.]])})

    def test_synthetic_root_demo_converges(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "examples/ssl_toy_config.json").read_text())
        initial, final = run(config)
        self.assertTrue(torch.isfinite(torch.tensor([initial, final])).all())
        self.assertLess(final, initial)


if __name__ == "__main__":
    unittest.main()
