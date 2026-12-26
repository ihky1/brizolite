import unittest
from collections import Counter

import torch
from brizolite.transfer66 import TRAIN,HELD,examples
from experiments.v66 import batches,objective


class TransferTests(unittest.TestCase):
    def test_disjoint(self):
        self.assertTrue(set(HELD).isdisjoint(TRAIN))
        seen = set()
        for test,familiar,n in [(False,False,3200),(True,False,1280),(True,True,1280)]:
            rows = list(examples(test,familiar))
            self.assertEqual(len(rows),n)
            states = {r["state"] for r in rows}
            self.assertFalse(states & seen)
            seen.update(states)
            counts = Counter((r["domain"],r["gold"]["logic"]) for r in rows)
            self.assertEqual(set(counts.values()),{n//8})
            for a,b in zip(rows[::2],rows[1::2]):
                self.assertEqual(a["state"],b["state"])
                self.assertEqual(a["gold"],b["gold"])
                self.assertNotEqual(a["questions"],b["questions"])

    def test_schedule(self):
        for seed in (17,29,43):
            for step in (1,2):
                order = list(batches(range(12800),seed,step))
                self.assertEqual(sorted(x for b in order for x in b),list(range(12800)))
                for b in order:
                    self.assertEqual([x+1 for x in b[:32:2]],b[1:32:2])
                    self.assertGreaterEqual(min(b[32:]),6400)

    def test_penalties(self):
        z = torch.zeros(64,2,requires_grad=True)
        rows = [dict(_teacher=torch.tensor([2.,-2.])) for _ in range(64)]
        losses = torch.ones(64)
        self.assertEqual(objective(losses,z,rows,"tasks").item(),1)
        kd = objective(losses,z,rows,"kd")
        self.assertGreater(kd.item(),1)
        self.assertEqual(kd.item(),objective(losses,z,rows,"full").item())
        with torch.no_grad():
            z[0,0] = 3
        full = objective(losses,z,rows,"full")
        self.assertGreater(full.item(),kd.item())
        full.backward()
        self.assertGreater(z.grad[0,0],0)
        self.assertLess(z.grad[32,0],0)
