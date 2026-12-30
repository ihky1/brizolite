import unittest
from experiments.ray144_data import question
from experiments.ray_v144 import torch,aligned,objective
from experiments.ray144_eval import np,difference


class UnifiedDecision(unittest.TestCase):
    def test_orders(self):
        for w in range(2,7):
            z = torch.randn(4,2,6)
            a,b = aligned(z,torch.full((4,),w))
            self.assertTrue(torch.equal(z[:,1,:w].flip(1),b[:,:w]))
            self.assertTrue(torch.equal(a[:,:w],z[:,0,:w]))
            self.assertEqual(a.softmax(1)[:,w:].sum().item(),0.)

    def test_mask(self):
        z = torch.randn(2,2,6,requires_grad=True)
        y = torch.tensor([[.8,.2,0,0,0,0],[0.,0.,1.,0.,0.,0.]])
        objective(z,torch.tensor([2,4]),y).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(z.grad[0,:,2:].abs().sum().item(),0.)

    def test_reversal(self):
        z = torch.randn(1,2,6)
        a,b = aligned(z,torch.tensor([3]))
        c,d = aligned(z.flip(1),torch.tensor([3]))
        self.assertTrue(torch.equal((a+b)[:,:3],(c+d)[:,:3].flip(1)))

    def test_bounds(self):
        for opts in (['a'],['a',' A'],list('abcdefg')):
            with self.assertRaises(ValueError):
                question('x','q',opts)

    def test_difference(self):
        r = difference(np.ones(320),np.zeros(320))
        self.assertEqual(r['tasks_won'],4)
        self.assertEqual(r['task_ci95'],[100,100])
