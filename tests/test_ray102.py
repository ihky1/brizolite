import unittest
import torch
from experiments.ray102_data import variants,FACTS,TOPICS,build,JUDGE
from experiments.ray_v102 import probability,temperatures


class DecisionChecks(unittest.TestCase):
    def test_pairs(self):
        for lang in FACTS:
            for i in range(1,11):
                rows = list(variants('choice',lang,i))
                self.assertEqual(len(rows),8)
                for a,b in zip(rows[::2],rows[1::2]):
                    self.assertEqual(a[:2],b[:2])
                    self.assertNotEqual(a[2],b[2])
                    self.assertNotEqual(a[3],b[3])

    def test_holdout(self):
        rows = [[JUDGE,t,'facts','English',t,0,[1,0,0,0]] for t in TOPICS]
        parts,real = build(rows)
        self.assertEqual([len(real[k]) for k in parts],[26,3,3])
        self.assertFalse(set(x[1] for x in parts['train']) & set(x[1] for x in parts['test']))

    def test_four_way(self):
        self.assertEqual(probability(torch.eye(4)).tolist(),[1,0,.5,.5])
        self.assertEqual(set(temperatures(torch.eye(4),torch.eye(4),[(JUDGE,)]*4)),{'advice'})
