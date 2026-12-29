import unittest
import numpy as np
import torch
from experiments.ray122_data import fresh, scenes, N
from experiments.ray_v122 import Prism, schedule
from experiments.ray122_eval import fit


class Generalization(unittest.TestCase):
    def test_squares(self):
        groups = list(fresh())
        self.assertEqual(len(groups),160)
        self.assertEqual(len({p for _,g in groups for p in g}),640)
        for _,((a,q),(b,r),(c,s),(d,t)) in groups:
            self.assertEqual((a,c,q,r),(b,d,s,t))
            self.assertNotEqual(a,c)
            self.assertNotEqual(q,r)

    def test_paraphrases(self):
        groups = list(scenes(4000,122))
        self.assertEqual(len({g[0][1] for g,v in groups[::4]}),30)
        self.assertTrue(all(2<=v<=18 for g,v in groups))

    def test_epoch(self):
        order = schedule(np.full(1000000,64),N)
        ids = np.concatenate([i for k,i,n in order])
        np.testing.assert_array_equal(np.sort(ids),np.arange(len(ids)))
        self.assertEqual(len(ids),1000000)
        for k,i,n in order:
            if k!='text':
                self.assertTrue((np.diff(i.reshape(-1,4),axis=1)==1).all())

    def test_latent(self):
        h = torch.arange(16.).view(4,4).requires_grad_()
        aux = Prism(4)
        pred,copy = aux(h,torch.tensor([2.]))
        self.assertEqual(copy.item(),64)
        pred.backward()
        self.assertTrue(torch.isfinite(h.grad).all())

    def test_temperature(self):
        z = np.tile([5.,-5.,-5.,-5.],100)
        t = fit(z)
        self.assertGreater(t,1)
        np.testing.assert_array_equal(z>0,z/t>0)
