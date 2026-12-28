from pathlib import Path
import unittest
from random import Random
from itertools import islice
from unittest.mock import patch

import numpy as np
import torch

from experiments.ray81_data import SIZES, N, natural, bool_split, reasoning
from experiments.v81 import batches, fit_temperature, objective


class GeneralizationTests(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(N,sum(SIZES.values()))
        self.assertEqual(N,5000000)
        self.assertNotIn("marco",SIZES)
        self.assertEqual(SIZES["ranking"]%4,0)

    def test_groups_and_padding(self):
        widths = np.random.default_rng(42).integers(1,113,size=47)
        order = batches(widths,3,35,17,8)
        seen = []
        for width,rank,ids in order:
            self.assertTrue(all(widths[ids]<=width))
            if rank:
                for group in ids.reshape(-1,4):
                    self.assertEqual((group[0]-3)%4,0)
                    self.assertEqual(group.tolist(),list(range(group[0],group[0]+4)))
            seen.extend(ids)
        self.assertEqual(sorted(seen),list(range(len(widths))))

    def test_listwise(self):
        y = torch.tensor([1.,0.,0.,0.])
        good = torch.tensor([3.,1.,-2.,-3.])
        bad = good.roll(1)
        self.assertLess(objective(good,y,True),objective(bad,y,True))
        self.assertAlmostEqual(objective(good,y,True).item(),objective(bad,y.roll(1),True).item(),places=5)

    def test_tempering(self):
        z = torch.tensor([-5.,5.,5.,5.])
        y = torch.tensor([0.,1.,0.,1.])
        t = fit_temperature(z,y)
        self.assertGreater(t,1.)
        self.assertTrue(((z/t>=0)==(z>=0)).all())

    def test_negatives(self):
        stream = natural("ranking",[("answer here","query","answer",["near","topic","other"])],[],Random(17))
        rows = list(islice(stream,4))
        self.assertEqual([r[3] for r in rows],[1,0,0,0])
        self.assertEqual(len(set(r[1] for r in rows)),1)
        self.assertEqual(rows[1][0],"near")

    def test_opposite_labels(self):
        stream = reasoning(Random(17),False)
        for _ in range(10):
            a,b = next(stream),next(stream)
            self.assertEqual(a[0],b[0])
            self.assertNotEqual(a[-1],b[-1])

    def test_calibration_passage_isolation(self):
        import json
        with patch("experiments.ray81_data.ZipFile") as z:
            z.return_value.__enter__.return_value.read.return_value = b"\n".join(
                json.dumps(dict(passage=str(i//2))).encode() for i in range(2000))
            train,cal = bool_split()
        self.assertEqual(len(cal),800)
        self.assertTrue(train)
        self.assertFalse({x["passage"] for x in train}&{x["passage"] for x in cal})

    def test_artifacts_match_report(self):
        import json
        from experiments.v81 import CKPT, Generalist, SEEDS
        if not (CKPT/"training.json").exists():
            self.skipTest("Requires local training results")
        report = json.loads((CKPT/"training.json").read_text())
        self.assertEqual(report["data"]["sizes"],SIZES)
        self.assertEqual(report["kd_count"],SIZES["snli"])
        for seed in SEEDS:
            self.assertEqual(report["seeds"][str(seed)]["examples"],N)
        if not Path(".ettin/config.json").exists():
            self.skipTest("Requires local Ettin")
        model = Generalist()
        self.assertEqual(sum(p.numel() for p in model.parameters()),report["parameters"])
        self.assertEqual(sum(p.numel() for p in model.trainable().values()),report["trainable"])
        for seed in SEEDS:
            model.restore(seed)
            self.assertAlmostEqual(model.temperature,report["seeds"][str(seed)]["temperature"])
