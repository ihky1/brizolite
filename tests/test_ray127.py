from random import Random
import unittest
from experiments.ray127_data import paraphrases,training_group,variants,KNOWN,TEST
from experiments.ray127_eval import report,effect,np
from experiments.ray_v127 import torch,objective


class SemanticTests(unittest.TestCase):
    def test_prompts(self):
        for t in KNOWN:
            self.assertEqual(len(set(paraphrases(t,'example?'))),20)
            g = training_group(t,'example?',Random(17))
            self.assertEqual(len(set(g)),4)
        for t in TEST:
            self.assertEqual(len(set(variants(t,'example?'))),4)

    def test_contrast(self):
        y = torch.tensor([0.,0.,1.,1.,1.,1.,0.,0.])
        z = (y*2-1).requires_grad_()
        loss = objective(z,y,True)
        self.assertLess(loss.item(),objective(-z,y,True).item())
        self.assertAlmostEqual(loss.item(),objective(-z,1-y,True).item(),places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_always_yes(self):
        y = np.tile([1,1,0,0],(160,1))
        r = report(np.ones_like(y),y)
        self.assertEqual((r['agree'],r['flip'],r['exact']),(1,0,0))
        self.assertEqual(report(y,y)['exact'],160)
        self.assertEqual(effect(y[:,0],y[:,0])['ci'],[0.,0.])
