import unittest
from itertools import islice
import numpy as np
import torch

from experiments.ray9_data import training,parse
from experiments.ray9_eval import scenarios,metrics
from experiments.ray_v9 import execute


class ExecutorTests(unittest.TestCase):
    def test_parser(self):
        for doc in ("Scores: A 1, A 2, C 4, D 3","Scores: A 1, B 1, C 4, D 3","A 1"):
            with self.assertRaises(ValueError):
                parse(doc)

    def test_equivariance(self):
        rule = torch.tensor([[2.,-3.,1.,-2.]])
        h = torch.randn(1,4,4,requires_grad=True)
        v = torch.tensor([[2,1,7,5]])
        s,b = execute(rule,h,v)
        self.assertEqual(b.argmax(-1).tolist(),[[2,3,0,1]])
        perm = [3,0,1,2]
        t,_ = execute(rule,h[:,perm],v[:,perm]+50)
        self.assertTrue(torch.allclose(t,s[:,perm],atol=1e-5))
        s.sum().backward()
        self.assertTrue(torch.isfinite(h.grad).all())

    def test_holdout(self):
        rows = list(scenarios())
        self.assertEqual(len(rows),6800)
        y = np.array([y for d,q,y in rows]).reshape(-1,34,4)
        self.assertTrue((y[:,:8].sum(-1)==2).all())
        m = metrics(y,y)
        self.assertTrue((m["exact"]==1).all() and (m["flip"]==0).all())
        for doc,q,y in islice(training(),500):
            names,x = parse(doc)
            self.assertEqual(len(names),len(y))
            if sum(y)==2:
                self.assertIn(sorted(sorted(x,reverse=True).index(v) for v,t in zip(x,y) if t),[[0,1],[2,3]])
