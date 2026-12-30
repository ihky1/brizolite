import unittest
from experiments.ray_v143 import torch,loss_fn,preservation,schedule,np
from experiments.ray143_eval import paired
from experiments.ray143_data import convert


class KnowledgePreservation(unittest.TestCase):
    def test_schedule(self):
        widths = [2,3,4,5]*384+[1]*1280
        batches = schedule(widths)
        self.assertEqual(len(batches),215)
        self.assertEqual(sorted(i for _,ids in batches for i in ids),list(range(len(widths))))
        for w,idx in batches:
            self.assertTrue(all(widths[i]==w for i in idx))
            self.assertLessEqual(w*len(idx),32)

    def test_kl(self):
        z = torch.tensor([[2.,-1.,3.]])
        self.assertAlmostEqual(preservation(z,z).item(),0,places=5)
        self.assertGreater(preservation(z,-z).item(),0)

    def test_parent_negative(self):
        z = torch.zeros(1,3,requires_grad=True)
        args = (torch.tensor([0]),torch.tensor([[1.,0.,0.]]),torch.ones(1))
        l = loss_fn(z,torch.tensor([[5.,2.,3.]]),*args,False)
        l.backward()
        self.assertGreater(z.grad[0,2],z.grad[0,1])

    def test_binary(self):
        z = torch.tensor([[2.],[-1.]])
        args = (z,-z,torch.tensor([1,0]),None,None)
        self.assertGreater(loss_fn(*args,True),loss_fn(*args,False))

    def test_alignment(self):
        _,_,opts,y = convert('openbook',dict(question_stem='x',choices=dict(text=['a','b'],label=['B','A']),answerKey='A'))
        self.assertEqual(opts[y],'b')

    def test_effect(self):
        a,b = np.ones(640),np.zeros(640)
        self.assertEqual(paired(a,b)['ci95'],[100.,100.])
