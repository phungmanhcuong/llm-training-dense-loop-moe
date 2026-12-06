from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from durable_io import atomic_json
from live_control import apply_control, consume_control, write_control


class LiveControlTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "control.json"
        self.parameter = torch.nn.Parameter(torch.tensor(1.0))
        self.opt = torch.optim.AdamW([self.parameter], lr=9e-5)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda step: .5)
        self.args = SimpleNamespace(lr=9e-5, steps=100000, stop_requested=False)
        self.hist = []

    def poll(self):
        return apply_control(
            self.path, 1000, self.opt, self.sched, self.args, self.hist,
            log=lambda *args, **kwargs: None,
        )

    def test_immediate_optimizer_rate_and_receipt(self):
        write_control(self.path, {"lr": 4.5e-5})
        receipt = self.poll()
        self.assertEqual(self.sched.base_lrs, [4.5e-5])
        # 🔴 Test the optimizer's actual next-update rate, not just metadata fields.
        self.assertEqual(self.opt.param_groups[0]["lr"], 2.25e-5)
        self.assertEqual(self.args.lr, 4.5e-5)
        self.assertTrue(Path(receipt.pending_path).exists())
        atomic_json(Path(self.directory.name) / "state.json", {"hist": self.hist})
        consume_control(receipt, 1000)
        self.assertFalse(Path(receipt.pending_path).exists())

    def test_new_arrival_survives_retirement(self):
        write_control(self.path, {"lr": 4.5e-5})
        first = self.poll()
        write_control(self.path, {"max_steps": 250000})
        consume_control(first, 1000)
        self.assertTrue(self.path.exists())
        second = self.poll()
        self.assertNotEqual(first.request_id, second.request_id)
        self.assertEqual(self.args.steps, 250000)

    def test_applied_claim_is_retired_not_replayed(self):
        # Saved but not retired (the run stopped in between): the next poll retires it
        # and does not apply it a second time.
        write_control(self.path, {"stop": True})
        first = self.poll()
        second = self.poll()
        self.assertIsNone(second)
        self.assertEqual(len(self.hist), 1)
        self.assertTrue(self.args.stop_requested)
        self.assertFalse(Path(first.pending_path).exists())
        self.assertEqual(len(list(self.path.parent.glob("*.applied_1000.*"))), 1)

    def test_new_request_is_read_after_an_unretired_claim(self):
        # Review round 1: a claim left over from before a restart used to hide the mailbox
        # for one poll, so a request published since then could be skipped.
        write_control(self.path, {"lr": 4.5e-5})
        self.poll()
        write_control(self.path, {"max_steps": 250000})
        receipt = self.poll()
        self.assertIsNotNone(receipt)
        self.assertEqual(self.args.steps, 250000)
        self.assertEqual(len(self.hist), 2)

    def test_folder_name_with_pending_in_it(self):
        folder = Path(self.directory.name) / "job.pending.1"
        folder.mkdir()
        self.path = folder / "control.json"
        self.path.write_text("{not json", encoding="utf-8")
        self.assertIsNone(self.poll())
        self.assertEqual(len(list(folder.glob("control.json.rejected.*"))), 1)

    def test_rejected_commands_preserved(self):
        # 🔴 Validate the whole command before applying any part; a bad stop field
        #    must not leave an otherwise valid LR change partially applied.
        for payload in (
            {"lr": 0}, {"lr": -1}, {"lr": .5}, {"lr": True}, {"lr": "abc"},
            {"max_steps": 1}, {"max_steps": 2000.5}, {"stop": "false"},
            {"lr": 4.5e-5, "stop": "false"}, {"unknown": 1},
        ):
            with self.subTest(payload=payload):
                write_control(self.path, payload)
                self.assertIsNone(self.poll())
                self.assertEqual(self.args.lr, 9e-5)
                self.assertFalse(self.hist)
        self.assertEqual(len(list(self.path.parent.glob("*.rejected.*"))), 10)

    def test_malformed_and_missing(self):
        self.assertIsNone(self.poll())
        self.path.write_text("{not json", encoding="utf-8")
        self.assertIsNone(self.poll())
        self.assertEqual(len(list(self.path.parent.glob("*.rejected.*"))), 1)
        consume_control(None, 1000)
        with self.assertRaises(TypeError):
            consume_control(str(self.path), 1000)

    def test_publisher_refuses_overwrite(self):
        write_control(self.path, {"stop": False})
        with self.assertRaises(FileExistsError):
            write_control(self.path, {"stop": True})


if __name__ == "__main__":
    unittest.main()
