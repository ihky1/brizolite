import unittest
from experiments.ray_v142 import Comparison,group,torch,objective
from experiments.ray142_data import convert,reorder,Random
from experiments.ray142_teacher import prompt


class Transfer(unittest.TestCase):
    def test_mask_and_permutation(self):
        h,z,m = group(torch.randn(7,1024),torch.randn(7),[2,5])
        model = Comparison(True)
        torch.nn.init.normal_(model.readout[-1].weight)
        logits = model(h,z,m)
        self.assertEqual(logits.softmax(1)[0,2:].sum().item(),0.)
        h[~m] = 100
        self.assertTrue(torch.allclose(logits,model(h,z,m)))
        idx = [2,0,1,4,3]
        self.assertTrue(torch.allclose(logits[:,idx],model(h[:,idx],z[:,idx],m[:,idx]),atol=1e-5))

    def test_interaction(self):
        for active in (False,True):
            model = Comparison(active)
            torch.nn.init.normal_(model.readout[-1].weight)
            h = torch.randn(1,3,1024,requires_grad=True)
            z = model(h,torch.zeros(1,3),torch.ones(1,3,dtype=torch.bool))
            z[0,0].backward()
            self.assertEqual(bool(h.grad[0,1].abs().sum()>0),active)

    def test_soft(self):
        z = torch.tensor([[2.,1.]],requires_grad=True)
        gold = torch.tensor([0])
        soft = torch.tensor([[.6,.4]])
        self.assertGreater(objective(z,gold,soft,True),objective(z,gold,soft,False))

    def test_alignment(self):
        row = convert('sciq',dict(question='x',correct_answer='right',distractor1='a',distractor2='b',distractor3='c'))
        d,q,opts,y = reorder(Random(142),*row)
        self.assertEqual(opts[y],'right')
        self.assertIn(chr(65+y)+'. right',prompt(d,q,opts))
