import unittest
import torch
import numpy as np
from experiments.ray111_data import generate
from experiments.ray11_holdout import held
from experiments.ray111_eval import stats
from experiments.ray111_jev import payload
from experiments.ray_v111 import ARMS,ROOT,Relation,consistency,values,load_head


class Relations(unittest.TestCase):
    def test_isolation(self):
        questions = {q for _,group in held() for _,q in group}
        for group in generate():
            self.assertTrue(questions.isdisjoint(q for _,q in group))
            self.assertEqual(len(set(group)),4)
            self.assertEqual(group[0][0],group[1][0])
            self.assertEqual(group[0][1],group[2][1])
            self.assertEqual(group[1][1],group[3][1])

    def test_numeric(self):
        self.assertLess(values('We have 8 items for 15 people.')[3],0)
        self.assertEqual(values('5, 5')[3],0)
        self.assertEqual(values('7 and 9 and 13')[0],0)
        self.assertEqual(values('one word')[0],0)

    def test_no_answer_leak(self):
        self.assertEqual(payload('X','Y'),{'model':'jev-1.16.0','state':{'context':'X'},
            'questions':{'answer':{'type':'noul','instructions':'Y'}}})

    def test_squares(self):
        self.assertEqual(stats(np.tile([.9,.1,.1,.9],160))['complete']['delta'],1)
        self.assertEqual(stats(np.ones(640))['complete']['delta'],0)
        self.assertLess(consistency(torch.tensor([2.,-2.,-2.,2.])),consistency(torch.ones(4)))

    def test_branches(self):
        args = [torch.randn(3,d) for d in [256,1,192,192,192]]
        args += [torch.randn(3,8,192),torch.ones(3,8,dtype=torch.bool),torch.randn(3,4)]
        for arm in ARMS:
            m = load_head(arm) if (ROOT/f'{arm}.safetensors').exists() else Relation(arm)
            z = m(*args)
            self.assertTrue(torch.isfinite(z).all())
            if arm=='no_compare':
                torch.testing.assert_close(z,m(*args[:-1],-args[-1]))
            if arm=='no_binding':
                torch.testing.assert_close(z,m(*args[:3],-args[3],-args[4],*args[5:]))
            if arm=='no_attention':
                torch.testing.assert_close(z,m(*args[:5],-args[5],*args[6:]))
