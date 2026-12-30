import unittest
import numpy as np
import torch
from experiments.ray15_format import compatibility,completion
from experiments.ray_v15 import Corpus,batches,row_ids,decision_loss,temperatures,scorer,classify
from experiments.ray15_pack import split
from experiments.ray15_eval import acceptance
from experiments.ray15_predict import Decision


class Foundation(unittest.TestCase):
    def test_completion(self):
        self.assertEqual(completion('A','She chose {answer}.','B'),('A','She chose B.'))
        self.assertIn('Alice ran',compatibility('Then _ ran','Who?','Alice'))
        self.assertIn('Who?',compatibility('They ran','Who?','Alice'))

    def test_independence(self):
        model = Decision.__new__(Decision)
        model.stats = {'compat':{'final_T':1}}
        def check(prompts,mode):
            self.assertTrue(all(('Alice' in p)^('Bob' in p) for p in prompts))
            return torch.tensor([1. if 'Alice' in p else -1. for p in prompts])
        model._scores = check
        self.assertEqual(model.verify('Story','Who?','Alice'),1)
        self.assertEqual(model.choose('Story','Who?',['Alice','Bob']),
                         model.choose('Story','Who?',['Bob','Alice'])[::-1])
        with self.assertRaises(ValueError):
            model.choose('Story','Who?',['Alice',' alice'])

    def test_groups(self):
        train,cal = split({'source':[(str(i),q,['x','y'],0) for i in range(500) for q in 'ab']})
        self.assertTrue(train and cal)
        self.assertFalse({r[1] for r in train}&{r[1] for r in cal})

    def test_ragged(self):
        x,end = Corpus(np.arange(6),[2,3,1]).batch(np.array([2,1]),'cpu')
        self.assertEqual(x.tolist(),[[5,5,5],[2,3,4]])
        self.assertEqual(end.tolist(),[0,2])
        widths = np.array([3,2,3])
        plan = batches(widths,np.ones(3),17,2)
        ids = [i for w,ix in plan for i in row_ids('compat',ix,w,np.cumsum(widths)-widths)]
        self.assertEqual(sorted(ids),list(range(8)))

    def test_objective(self):
        z = torch.tensor([[2.,-2.]],requires_grad=True)
        y = torch.tensor([[1.,0.]])
        for verify in (True,False):
            loss = decision_loss(z,y,torch.ones(1),verify)
            self.assertLess(loss,decision_loss(-z,y,torch.ones(1),verify))
        loss.backward()
        self.assertLess(z.grad[0,0],0)
        self.assertGreater(temperatures(z,torch.tensor([0])),0)
        h,proj = torch.randn(2,1024),torch.randn(8,1024)
        for mode in ('direct','compat'):
            torch.testing.assert_close(classify(mode,h,proj,scorer(mode)),classify(mode,h,proj))

    def test_threshold(self):
        rows = [('task','','',['a','b'],0)]*2
        stats = acceptance(rows,np.array([[1.,2.,3.],[-1.,-2.,3.]]))
        self.assertEqual((stats['none'],stats['multiple'],stats['incorrect_accepted']),(1,1,1))
