import unittest
import torch
from experiments.ray_v104 import groups,contrast,ROOT,model
from experiments.ray103_jev import cases
from experiments.ray_v103 import E5


class SemanticContrast(unittest.TestCase):
    def test_isolation(self):
        held = {(r['context'],r['question']) for r in cases()}
        for group in groups(4096):
            self.assertEqual(len(group),8)
            self.assertTrue(held.isdisjoint(group))
            for a,b in zip(group[::2],group[1::2]):
                self.assertEqual(a[1],b[1])
                self.assertNotEqual(a[0],b[0])

    def test_loss(self):
        correct = torch.tensor([3.,-3.]*4)
        self.assertLess(contrast(correct),contrast(-correct))
        self.assertLess(contrast(correct),contrast(torch.zeros_like(correct)))

    @unittest.skipUnless(E5.exists() and (ROOT/'prism.safetensors').exists(),'needs local weights')
    def test_shared(self):
        for arm in ('control','prism'):
            net = model(arm)
            self.assertIsNone(net.judgment.core)
            self.assertEqual([next(layer.parameters()).requires_grad for layer in
                              net.judgment.multi.encoder.layer],[False]*10+[True]*2)
            self.assertEqual(len(net.score(next(groups(1)))),8)
