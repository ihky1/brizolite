from itertools import islice
from random import Random
import unittest
import numpy as np
import torch

from experiments.ray84_data import train_groups,panel,MASKS
from experiments.ray84_eval import rank_metrics
from experiments.v84 import group_loss,plan


class RuleUnderstanding(unittest.TestCase):
    def test_schedule(self):
        order = plan(17)
        self.assertEqual(order.shape,(1000,800))
        self.assertTrue(np.array_equal(np.sort(order.ravel()),np.arange(800000)))
        self.assertTrue((np.diff(order[:,:512].reshape(-1,8),axis=1)==1).all())
        self.assertTrue(((order[:,512:576]>=512000)&(order[:,512:576]<576000)).all())

    def test_counterfactual(self):
        for g in islice(train_groups(Random(84)),500):
            self.assertEqual(len(set(x[0] for x in g)),1)
            scores = {n:int(v) for n,v in (p.split() for p in g[0][0][8:].split(", "))}
            order = sorted(scores,key=scores.get,reverse=True)
            selected = []
            for block in (g[:4],g[4:]):
                mask = tuple(sorted(1+order.index(q.split()[1]) for d,q,t,y in block if y))
                self.assertNotIn(mask,MASKS)
                selected.append(mask)
            self.assertNotEqual(*selected)
            self.assertEqual(len(selected[0]),len(selected[1]))

    def test_group_metrics(self):
        data = list(panel())
        self.assertEqual(len(set(x[0] for x in data)),200)
        y = np.array([x[-1] for x in data],bool).reshape(200,4,2,4)
        self.assertTrue((y.sum(-1)==2).all())
        self.assertTrue((y[:,:,0]==y[:,:,1]).all())
        self.assertTrue((rank_metrics(y,y)["exact"]==1).all())
        self.assertTrue((rank_metrics(np.zeros_like(y),y)["rank"]==.5).all())

    def test_loss(self):
        y = torch.tensor([1.,0,0,0,0,1,0,0])
        s = 8*y-4
        self.assertLess(group_loss(s,y),group_loss(-s,y))
