import unittest
import numpy as np
import torch
from experiments.ray11_contrast import squares
from experiments.ray11_holdout import held
from experiments.ray11_eval import metric
from experiments.ray103_jev import cases
from experiments.ray_v11 import objective,reversal,Refiner,restore,ROOT


class KnowledgeTransfer(unittest.TestCase):
    def test_isolation_and_structure(self):
        train = {v for group in squares(16384) for v in group}
        test = list(held())
        self.assertEqual(len(test),160)
        self.assertEqual(len({v for _,g in test for v in g}),640)
        self.assertTrue(train.isdisjoint((r['context'],r['question']) for r in cases()))
        for _,g in test:
            self.assertTrue(train.isdisjoint(g))
            self.assertTrue({q for d,q in train}.isdisjoint(q for d,q in g))
            self.assertEqual(g[0][0],g[1][0])
            self.assertEqual(g[0][1],g[2][1])
            self.assertNotEqual(g[0][0],g[2][0])
            self.assertNotEqual(g[0][1],g[1][1])

    def test_reversal(self):
        z = np.tile([2.,-2.,-2.,2.],160)
        self.assertEqual(metric(z)['complete'],1)
        self.assertEqual(metric(np.abs(z))['complete'],0)
        self.assertLess(reversal(torch.tensor(z)),reversal(torch.tensor(-z)))

    def test_mining(self):
        z = torch.arange(8,dtype=torch.float32,requires_grad=True)
        objective(z,torch.zeros_like(z)).backward()
        self.assertGreater(z.grad[-1],2*z.grad[-2])

    def test_refiner(self):
        head = Refiner()
        out = head(torch.ones(8,256),torch.zeros(8))
        self.assertEqual(len(out),3)
        out[-1].mean().backward()
        self.assertIsNotNone(head.step.weight_hh.grad)

    @unittest.skipUnless((ROOT/'full-layers.safetensors').exists(),'needs weights')
    def test_reload(self):
        for arm in ('partial','full'):
            m = restore(arm)
            self.assertFalse(hasattr(m,'state'))
            self.assertEqual(len(m.score(next(squares(1)))),4)
            self.assertIsNone(m.judgment.core)

    def test_roundtrip(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import experiments.ray_v11 as v
        if not v.E5.exists():
            self.skipTest("local E5 required")
        with tempfile.TemporaryDirectory() as tmp, patch.object(v,'OUT',Path(tmp)), patch.object(v,'ROOT',Path(tmp)):
            net = v.Transfer('full')
            word = net.judgment.multi.embeddings.word_embeddings.weight
            before = word.detach().clone()
            with torch.no_grad():
                word[::40000,0] += .001
                word[-1,0] -= .001
            v.save(net,'full',before)
            self.assertEqual(len(list(Path(tmp).glob('full-*'))),8)
            copy = v.restore('full')
            restored = copy.judgment.multi.embeddings.word_embeddings.weight
            torch.testing.assert_close(restored[:,0],word[:,0],atol=1e-6,rtol=0)
