import unittest
from experiments.ray145_data import interventions,Random
from experiments.ray_v145 import torch,variants,schedule,objective


class Bias(unittest.TestCase):
    def test_blank(self):
        z = torch.tensor([[[[4.,1.],[1.,4.]],[[2.,0.],[0.,2.]]]])
        v = variants(z,torch.tensor([2]))
        self.assertTrue(torch.equal(v['calibrated'],torch.tensor([[3.,1.]])))
        self.assertTrue(torch.equal(v['one'],v['reverse']))

    def test_reversal(self):
        z = torch.randn(4,2,2,6)
        for w in range(2,7):
            widths = torch.full((4,),w)
            p = variants(z,widths)['calibrated'].softmax(1)
            q = variants(z.flip(2),widths)['calibrated'].softmax(1)
            self.assertTrue(torch.allclose(p[:,:w],q[:,:w].flip(1),atol=1e-6))
            self.assertEqual(p[:,w:].sum().item(),0.)

    def test_examples(self):
        rows = list(interventions(Random(145)))
        self.assertEqual(len(rows),192)
        for (negative,positive),q,opts in rows:
            self.assertNotEqual(negative,positive)
            self.assertEqual(len(opts),2)
            if 'two statements' in q:
                self.assertEqual(positive.split()[0],positive.split()[-1].strip('.'))
                self.assertNotEqual(negative.split()[0],negative.split()[-1].strip('.'))
            else:
                self.assertEqual(positive.split()[0],q.split()[1])
                self.assertNotEqual(negative.split()[0],q.split()[1])

    def test_margin(self):
        t = torch.eye(2)[[0,1,1,0]]
        self.assertLess(objective(t,t,True),objective(1-t,t,True))

    def test_group_integrity(self):
        order = schedule([('contrast',0,4),('list',4,24),('pair',28,2)])
        self.assertEqual(sorted(i for _,idx in order for i in idx),list(range(30)))
