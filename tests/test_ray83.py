from collections import Counter
from random import Random
import unittest

import numpy as np
import torch

from experiments.ray83_data import HELD, SIZES, changed, numeric, wording
from experiments.ray83_eval import fuse
from experiments.ray83_panels import fresh
from experiments.v83 import agreement, plan


class SemanticTransfer(unittest.TestCase):
    def test_schedule(self):
        order = plan(17)
        self.assertEqual(order.shape,(2500,640))
        self.assertTrue(np.array_equal(np.sort(order.ravel()),np.arange(sum(SIZES.values()))))
        for start,end,unit in [(0,256,2),(256,416,4)]:
            x = order[:,start:end].reshape(-1,unit)
            self.assertTrue((x[:,0]%unit==0).all())
            self.assertTrue((np.diff(x,axis=1)==1).all())

    def test_balanced_and_disjoint(self):
        rows = list(fresh())
        self.assertEqual(Counter((f,y) for f,d,q,y in rows),{(f,y):200 for f in HELD for y in (0,1)})
        self.assertEqual(len({d for _,d,_,_ in rows}),800)
        for (f,d,q,y),(g,e,p,z) in zip(rows[::2],rows[1::2]):
            self.assertEqual((f,d,y),(g,e,z))
            self.assertNotEqual(q,p)
            scores = [int(x.split()[-1]) for x in d.split(", ")]
            if f=="equal_ends":
                self.assertEqual(len(set(scores)),3)
                self.assertEqual(y,scores[0]==scores[-1])

    def test_pairs(self):
        rng = Random(231)
        for _ in range(100):
            for gen in (wording,numeric,changed):
                a,b = gen(rng)
                self.assertEqual(a[-1]==b[-1],gen is not changed)
                if gen is changed:
                    self.assertEqual(a[1],b[1])

    def test_consistency(self):
        y = torch.tensor([1.,1.,0.,1.])
        self.assertEqual(agreement(torch.tensor([2.,2.,-3.,3.]),y),0)
        self.assertGreater(agreement(torch.tensor([2.,2.,3.,3.]),y),0)

    def test_fusion(self):
        self.assertEqual(fuse([.1]*10).tolist(),list(range(10)))
        order = fuse([.3,.2,.1,.9])
        self.assertEqual(sorted(order),list(range(4)))
        self.assertNotEqual(order.tolist(),[0,1,2,3])
