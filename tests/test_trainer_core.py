import copy
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from durable_io import atomic_write
from live_control import apply_control, consume_control, write_control
from metrics import unpack_bits
from cli import normalize_args, parser
from evaluation import LADDER, evaluate
from model import Model
from provenance import sha256_file
from trainer_core import Remote, effective_config, optimizer_for, restore_checkpoint, SCHEMA


def arguments(family="loop", extra=()):
    common = [
        "--fresh", "--dev", "cpu", "--no-amp", "--no-compile", "--no-fused",
        "--layers", "2", "--d", "16", "--dff", "32", "--heads", "2",
        "--steps", "20", "--every", "5", "--warmup", "3", "--pos", "rope",
    ]
    return normalize_args(parser(family).parse_args(common + list(extra)), family)


class TrainerTests(unittest.TestCase):
    def test_tying_and_initialization_control(self):
        a = arguments(extra=["--loops", "1", "--loop_norm", "end"])
        torch.manual_seed(1337)
        first = Model(a, 122, 18)
        b = arguments(extra=["--loops", "2", "--loop_norm", "end", "--init_depth", "2"])
        torch.manual_seed(1337)
        second = Model(b, 122, 18)
        self.assertEqual(
            sum(p.numel() for p in first.parameters()),
            sum(p.numel() for p in second.parameters()),
        )
        self.assertEqual(set(first.state_dict()), set(second.state_dict()))
        for name, value in first.state_dict().items():
            self.assertTrue(torch.equal(value, second.state_dict()[name]), name)
        self.assertEqual(len(second.layers), 2)

        # 🟢 Test the entire initialization treatment, not one sampled standard deviation.
        # Only attention/FFN residual output weights change at fixed seed and dimensions.
        c = arguments(extra=["--loops", "2", "--loop_norm", "end"])
        torch.manual_seed(1337)
        scaled = Model(c, 122, 18)
        for name, value in first.named_parameters():
            other = dict(scaled.named_parameters())[name]
            if name.endswith(("o.weight", "fc2.weight")):
                torch.testing.assert_close(other, value / (2 ** 0.5))
            else:
                self.assertTrue(torch.equal(value, other), name)

    def test_campaign_parameter_arithmetic(self):
        # 🟡 This is a proposed executable gate; the count below also follows directly
        # from the supplied Linear/LayerNorm dimensions. No execution is claimed.
        for loops, init_depth in ((1, 8), (2, 16), (2, 8), (1, 16)):
            a = arguments(extra=[
                "--layers", "8", "--loops", str(loops), "--d", "256",
                "--dff", "1024", "--heads", "4", "--init_depth", str(init_depth),
            ])
            model = Model(a, 122, 18)
            self.assertEqual(sum(p.numel() for p in model.layers[0].parameters()), 788736)
            total = sum(p.numel() for p in model.parameters())
            self.assertEqual(total, 6372864)
            self.assertEqual(total - model.emb.weight.numel(), 6341632)

    def test_real_evaluator_mapping_is_seed_independent(self):
        lengths = torch.tensor(list(reversed(LADDER)) * 2)
        X = torch.full((len(lengths), 18), 121, dtype=torch.long)
        Y = torch.arange(len(lengths)) % 120
        for index, level in enumerate(lengths.tolist()):
            X[index, :level] = index
            X[index, level] = 120
        order = sorted(range(len(lengths)), key=lambda i: (int(lengths[i]), i))
        manifest = {"row_indices": order}

        class Oracle(torch.nn.Module):
            def forward(self, x):
                logits = torch.zeros(len(x), 18, 122)
                identity = x[:, 0]
                prediction = identity + identity.remainder(2)
                logits.scatter_(2, prediction[:, None, None].expand(-1, 18, 1), 1)
                return logits, torch.tensor(0.), torch.tensor(0.), ()

        model = Oracle()
        for seed in (1337, 2024):
            torch.manual_seed(seed)
            _, packed, _ = evaluate(
                model, (X, Y, lengths), manifest, nullcontext, "cpu", batch_size=1
            )
            self.assertEqual(
                unpack_bits(packed, len(order)), [index % 2 == 0 for index in order]
            )

    def test_real_optimizer_scheduler_resume(self):
        a = arguments()
        torch.manual_seed(11)
        model = Model(a, 122, 18)
        opt, names = optimizer_for(model, a)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / a.warmup, 1))
        generator = torch.Generator().manual_seed(19)

        def update(m, o, s, g):
            tokens = torch.randint(120, (3, 5), generator=g)
            target = torch.randint(120, (3,), generator=g)
            o.zero_grad(set_to_none=True)
            logits, aux, z, diagnostics = m(tokens)
            loss = torch.nn.functional.cross_entropy(logits[:, -1], target)
            loss.backward()
            o.step()
            s.step()
            return tokens

        for _ in range(3):
            update(model, opt, sched, generator)
        import random
        ck = copy.deepcopy({
            "schema": SCHEMA, "launch_config": effective_config(a),
            "dataset_hashes": {}, "source_hashes": {}, "optimizer_group_names": names,
            "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
            "gen": generator.get_state(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": [], "python_rng": random.getstate(), "step": 3,
            "hist": [], "grok_step": None, "cohort": "test",
            "runtime": {"lr": a.lr, "steps": 20, "stop_requested": False},
        })
        next_tokens = update(model, opt, sched, generator)
        restored = Model(a, 122, 18)
        opt2, names2 = optimizer_for(restored, a)
        sched2 = torch.optim.lr_scheduler.LambdaLR(
            opt2, lambda s: min((s + 1) / a.warmup, 1)
        )
        generator2 = torch.Generator()
        completed, _, _, _ = restore_checkpoint(
            ck, restored, opt2, sched2, generator2, a, effective_config(a), {}, {}, names2
        )
        self.assertEqual(completed, 3)
        self.assertTrue(torch.equal(next_tokens, update(restored, opt2, sched2, generator2)))
        for x, y in zip(model.parameters(), restored.parameters()):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual(sched.state_dict(), sched2.state_dict())
        self.assertTrue(torch.equal(generator.get_state(), generator2.get_state()))
        for p1, p2 in zip(model.parameters(), restored.parameters()):
            for name in ("step", "exp_avg", "exp_avg_sq"):
                self.assertTrue(torch.equal(opt.state[p1][name], opt2.state[p2][name]))

        # 🟡 This unit test exercises state restoration, not process restart, CUDA
        # compilation, S3, or live-control replay. Those need separate integration gates.

    def test_control_persist_then_retire_and_crash_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "control.json"
            a = arguments()
            model = Model(a, 122, 18)
            opt, _ = optimizer_for(model, a)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
            hist = []
            write_control(path, {"lr": 4.5e-5, "max_steps": 40})
            receipt = apply_control(path, 5, opt, sched, a, hist)
            self.assertTrue(Path(receipt.pending_path).exists())
            saved = Path(directory) / "checkpoint.pt"
            atomic_write(saved, lambda f: torch.save({
                "hist": hist, "lr": a.lr, "steps": a.steps,
                "opt": opt.state_dict(), "sched": sched.state_dict(),
            }, f))
            recovered = torch.load(saved, weights_only=False)
            self.assertEqual(recovered["steps"], 40)
            self.assertEqual(recovered["opt"]["param_groups"][0]["lr"], 4.5e-5)
            consume_control(receipt, 5)
            self.assertFalse(Path(receipt.pending_path).exists())

    def test_remote_commit_and_integrity(self):
        # 🟡 Fake transport tests publication ordering/integrity, not AWS permissions,
        # multipart semantics, throughput, interruption notices, or actual recovery.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = arguments()
            a.ckpt_dir = str(root / "ck")
            a.s3_uri = "s3://test/cohort"
            a.s3_secs = 1200
            remote = Remote(a)
            checkpoint = root / "state.pt"
            result = root / "result.json"
            checkpoint.write_bytes(b"checkpoint one")
            result.write_text("{}")
            objects = {}
            calls = []

            def transfer(source, destination):
                source, destination = str(source), str(destination)
                calls.append((source, destination))
                if source.startswith("s3://"):
                    Path(destination).write_bytes(objects[source])
                else:
                    objects[destination] = Path(source).read_bytes()

            with patch.object(remote, "transfer", side_effect=transfer):
                remote.sync(checkpoint, result, force=True)
                pointer = json.loads(objects[remote.uri("latest.json")])
                self.assertEqual(pointer["sha256"], sha256_file(checkpoint))
                self.assertTrue(calls[0][1].endswith(pointer["checkpoint"]))
                self.assertTrue(calls[1][1].endswith("latest.json"))
                destination = root / "recovery" / "ckpt_latest.pt"
                remote.pull(destination)
                self.assertEqual(destination.read_bytes(), checkpoint.read_bytes())

                # 🔴 Failed immutable-object upload must not advance the commit pointer.
                old_pointer = objects[remote.uri("latest.json")]
                with patch.object(remote, "transfer", side_effect=RuntimeError("offline")):
                    with self.assertRaises(RuntimeError):
                        remote.sync(checkpoint, result, force=True)
                self.assertEqual(objects[remote.uri("latest.json")], old_pointer)

                destination.unlink()
                objects[remote.uri(pointer["checkpoint"])] = b"corrupt"
                with self.assertRaises(ValueError):
                    remote.pull(destination)
                self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
