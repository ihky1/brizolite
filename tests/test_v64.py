import unittest
import torch

from experiments.v64 import batches,groups,penalties,scores


class BindingTest(unittest.TestCase):
    def test_interventions(self):
        for test in (False,True):
            for g in groups(test):
                truth = [r["gold"]["logic"]=="true" for r in g]
                for i,row in enumerate(g):
                    # index bits: a, b, extra, target
                    flip = i ^ (4 if i&1 else 8)
                    self.assertNotEqual(truth[flip],truth[i])
                    self.assertEqual(truth[i^2],truth[i])
                    self.assertEqual(g[i^2]["questions"],row["questions"])
                    self.assertEqual(g[i^1]["state"],row["state"])
                    self.assertNotEqual(g[i^1]["questions"],row["questions"])
        self.assertEqual(scores(g,truth)["complete"],1)
        constant = scores(g,[True]*16)
        self.assertEqual(constant["binding"],0)
        self.assertEqual(constant["counter_correct"],0)
        self.assertEqual(constant["flips"],0)
        self.assertEqual(constant["stable_correct"],.5)
        correct = (torch.tensor(truth).float()*2-1).reshape(1,2,2,2,2)*5
        b,d,c = penalties(correct)
        self.assertEqual(d.item(),0)
        self.assertLess(b.item(),.001)
        self.assertLess(c.item(),.001)
        self.assertGreater(penalties(correct.flip(3)*torch.tensor([1,-1]).view(1,1,1,2,1))[1],0)

    def test_batches(self):
        bank = list(range(12800))
        for seed in (17,29,43):
            for step in (1,2):
                order = list(batches(bank,seed,step))
                self.assertEqual(sorted(i for batch in order for i in batch),bank)
                for batch in order:
                    for i in (0,16):
                        self.assertEqual(batch[i:i+16],list(range(batch[i],batch[i]+16)))
