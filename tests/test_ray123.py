import unittest
import numpy as np
import torch
from experiments.ray123_data import rules,worlds
from experiments.ray_v123 import Simulator, Decision, causal_loss
from experiments.ray123_eval import causal


class CausalWorlds(unittest.TestCase):
    def test_rules(self):
        tables = [t for t,_ in rules()]
        self.assertEqual(len(set(tables[:68])),68)
        self.assertTrue(all(set(t)=={0,1} for t in tables[:68]))

    def test_edits(self):
        for pairs,y in worlds(56,68,4,91):
            facts = [dict(t.split(' is ') for t in d[:-1].split('. ')) for d,q in pairs]
            self.assertEqual(len({q for d,q in pairs}),1)
            self.assertEqual(y[0],y[-1])
            self.assertEqual(len({d for d,q in pairs}),5)
            for x in facts[1:]:
                self.assertEqual(sum(v!=x[k] for k,v in facts[0].items()),1)

    def test_scoring(self):
        gold = np.array([y for _,y in worlds(56,68,4,91)])
        perfect = causal(2*gold-1,gold)
        self.assertEqual(perfect['complete']['delta'],1)
        self.assertEqual(perfect['transition_accuracy'],1)
        copied = causal(np.repeat(2*gold[:,0]-1,5),gold)
        self.assertEqual(copied['changed'],0)
        self.assertEqual(copied['stable'],1)

    def test_forecast(self):
        h = torch.randn(10,16,requires_grad=True)
        s = Simulator(16)
        clf = torch.nn.Linear(16,1)
        self.assertEqual(s(h)[0].shape,(10,4,16))
        loss = causal_loss(h,torch.zeros(10),clf,s)+Decision(clf,s)(h).mean()
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in s.parameters()))
        self.assertTrue(torch.equal(Decision(clf,None)(h),clf(h)))
