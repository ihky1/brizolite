import unittest
import numpy as np

from brizolite.language65 import examples
from experiments.calibrate65 import fit_temperature, metrics
from experiments.v65 import batches


class LanguageTests(unittest.TestCase):
    def test_splits(self):
        seen = set()
        for name,n in (("train",3200),("cal",1280),("test",1280)):
            rows = list(examples(name))
            self.assertEqual(len({r["id"] for r in rows}),n)
            states = {r["state"] for r in rows}
            self.assertFalse(seen & states)
            seen.update(states)
            self.assertEqual(sum(r["gold"]["logic"]=="true" for r in rows),n//2)
            for x,y in zip(rows[::2],rows[1::2]):
                self.assertEqual(x["source"],y["source"])
                self.assertEqual(x["gold"],y["gold"])
                self.assertNotEqual(x["state"],y["state"])
                self.assertNotEqual(x["questions"],y["questions"])
        for x,y in zip(examples(),examples(plain=True),strict=True):
            self.assertEqual(x["id"],y["id"])
            self.assertEqual(x["gold"],y["gold"])

    def test_order(self):
        for seed in (17,29,43):
            for step in (1,2):
                order = list(batches(range(12800),seed,step))
                self.assertEqual(len(order),200)
                self.assertEqual(sorted(i for batch in order for i in batch),list(range(12800)))

    def test_calibration(self):
        z = np.array([10.,10.,-10.,-10.])
        y = np.array([True,False,False,False])
        t = fit_temperature(z,y)
        raw,scaled = metrics(z,y,1.),metrics(z,y,t)
        self.assertAlmostEqual(t,10/np.log(3))
        self.assertAlmostEqual(scaled["ece"],0)
        self.assertEqual(raw["accuracy"],scaled["accuracy"])
        for key in ("brier","nll"):
            self.assertLess(scaled[key],raw[key])

    def test_temperature_and_reset(self):
        from pathlib import Path
        from brizolite.v3 import NanoV3
        from brizolite.language65 import CAL
        from brizolite.logic61 import worlds
        cal = {row["state"] for row in worlds(CAL,"cal")}
        self.assertFalse(cal.intersection(row["state"] for row in examples("test")))
        if not Path(".ettin/config.json").exists():
            self.skipTest("Local weights required")
        import torch
        torch.set_num_threads(2)
        model = NanoV3("joint",".ettin")
        row = next(examples("test"))
        q = row["questions"]["logic"]
        for arm in ("semantic","plain","retain"):
            path = Path(f"checkpoints/nano-v6.5/{arm}/joint-17.safetensors")
            if not path.exists():
                continue
            model.restore(path)
            t = model.temperature(q)
            self.assertGreater(t,1)
            self.assertEqual(model.temperature(dict(q,criteria={"a":"Blue","b":"Green"})),1)
            p = model.predict(row["state"],row["questions"])["logic"]["true"]
            model.yes_no_temperature = 1.
            raw = model.predict(row["state"],row["questions"])["logic"]["true"]
            self.assertLessEqual(abs(p-.5),abs(raw-.5)+1e-6)
            self.assertEqual(p>.5,raw>.5)
        model.restore("checkpoints/nano-v6.4/binding/joint-17.safetensors")
        self.assertEqual(model.temperature(q),1)
