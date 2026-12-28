import importlib.util
from pathlib import Path
import tempfile
import unittest

from svlensbench.metrics import TASKS


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "optional train dependencies")
class TestHeads(unittest.TestCase):
    def test_seven_tasks_and_presence(self):
        import numpy as np
        from svlensbench.model import fit, predict
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for task in TASKS:
                labels = {"genotype": ["0/0", "0/1", "1/1"],
                          "insertion": ["F", "L", "A"]}.get(task, ["0", "1"])
                ids = np.array([str(i) for i in range(24)])
                x = dict(sample=np.array(["D"] * 24), record=ids, embedding=rng.normal(size=(24, 8)))
                y = dict(group=ids, truth=np.array(labels * (24 // len(labels))),
                         split=np.array(["train"] * 18 + ["validation"] * 6))
                if task == "genotype":
                    x["reads"] = rng.normal(size=(24, 35))
                holdout = dict(x, sample=np.array(["E"] * 24))
                np.savez(path / "input.npz", **x, **y)
                np.savez(path / "test.npz", **holdout)
                fit(task, path / "input.npz", path / task, epochs=2)
                output = predict(path / task, path / "test.npz")
                self.assertEqual(len(output), 24)
                if task == "genotype":
                    fit(task, path / "input.npz", path / "masked", epochs=2, remove_quality=True)
                    a = predict(path / "masked", path / "test.npz")
                    c = predict(path / task, path / "test.npz", replace_quality=True)
                    holdout["reads"][:, [1, 11, 21]] = 300
                    np.savez(path / "test.npz", **holdout)
                    self.assertEqual(a, predict(path / "masked", path / "test.npz"))
                    self.assertEqual(c, predict(path / task, path / "test.npz", replace_quality=True))
                y["group"] = np.array(["g"] * 24)
                np.savez(path / "overlap.npz", **x, **y)
                with self.assertRaisesRegex(ValueError, "share a group"):
                    fit(task, path / "overlap.npz", path / "invalid")

