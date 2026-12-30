import unittest
from experiments.ray13_data import counter,variants,TEST
from experiments.ray_v13 import Reasoner,MODES,objective,torch
from experiments.ray13_eval import counter as score,np


class Factorization(unittest.TestCase):
    def test_squares(self):
        for g in counter(80,True):
            (a,q),(b,r),(c,s),(d,t) = g
            self.assertEqual((a,c,q,r),(b,d,s,t))
            self.assertNotEqual(a,c)
            self.assertNotEqual(q,r)
        y = np.tile([1,0,0,1],(40,1))
        self.assertEqual(score(y,y)['exact'],40)
        self.assertEqual(score(np.ones_like(y),y)['exact'],0)
        for t in TEST:
            self.assertEqual(len(set(variants(t,'sample?'))),4)

    def test_isolation(self):
        m = Reasoner('separate').eval()
        s,q,j,p = torch.randn(4,9,1024),torch.randn(4,5,1024),torch.randn(4,1024),torch.randn(4)
        z,sign = m(s,q,j,p)
        self.assertTrue(torch.equal(z,m(s,q,None,1-p)[0]))
        self.assertTrue(torch.equal(sign,m(-s,q,j,p)[1]))

    def test_ablation_gradients(self):
        f = [torch.randn(8,9,1024),torch.randn(8,5,1024),torch.randn(8,1024),torch.randn(8)]
        y = torch.tensor([1.,1,0,0,1,0,0,1])
        for mode in MODES:
            m = Reasoner(mode)
            loss = objective(m,f,y,1-y,torch.tensor([True,False]))
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))
