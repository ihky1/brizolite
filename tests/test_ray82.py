import unittest
from itertools import islice
from random import Random

import numpy as np
import torch

from experiments.ray82_data import OLD,SIZES,negation,tables,updates
from experiments.v82 import CUT,SIZE,action_loss,pcgrad,plan
from experiments.ray82_summary import compare,SKILLS


class Preservation(unittest.TestCase):
    def test_schedule(self):
        old,new = plan(17)
        self.assertEqual(sum(SIZES.values()),OLD)
        self.assertEqual(old.shape,new.shape)
        self.assertEqual(old.shape,(6250,SIZE))
        for matrix,offset in ((old,0),(new,OLD)):
            self.assertTrue(np.array_equal(np.sort(matrix.ravel()),np.arange(offset,offset+OLD)))
        rank = old[(old[:,0]>=500000)&(old[:,0]<1900000)]
        self.assertEqual(rank.size,1400000)
        self.assertTrue(np.all(np.diff(rank.reshape(-1,4),axis=1)==1))
        self.assertTrue((new[:CUT//SIZE]<OLD+CUT).all())
        actions = new[CUT//SIZE:].reshape(-1,8)
        self.assertTrue(np.all(np.diff(actions,axis=1)==1))
        self.assertTrue((actions[:,0]%8==0).all())
        for i,stage in enumerate(np.split(new[:CUT//SIZE],3)):
            self.assertEqual(int(((stage[:,0]-OLD)//1500000==i).sum()),1251)

    def test_projection(self):
        a,b = torch.tensor([1.,0.]),torch.tensor([-1.,1.])
        v,conflict = pcgrad(a,b)
        self.assertTrue(conflict)
        self.assertTrue(torch.allclose(v,torch.tensor([.25,.75])))
        for right in (a,-a,a*0):
            self.assertTrue(torch.allclose(pcgrad(a,right)[0],(a+right)/2))

    def test_teacher_signal(self):
        scores = torch.zeros(16,requires_grad=True)
        y = torch.tensor([1.]+[0.]*7).repeat(2)
        hard = action_loss(scores,y)
        soft = action_loss(scores,y,y.view(2,8))
        g,h = [torch.autograd.grad(loss,scores)[0] for loss in (hard,soft)]
        self.assertTrue((h[y==1]<g[y==1]).all())
        self.assertTrue((h[y==0]>0).all())

    def test_labels(self):
        for stream in (negation,updates):
            x = list(islice(stream(Random(82)),4))
            self.assertEqual([r[3] for r in x[::2]],[1,0])
            self.assertEqual(x[1][3],x[3][3])
        rows = list(islice(tables(Random(82)),32))
        self.assertEqual([sum(r[3] for r in rows[i::8]) for i in range(8)],[2,2,2,1,3,1,2,3])

    def test_paired_uncertainty(self):
        raw = {k:np.ones((3,60)) for k in SKILLS}
        empty = {k:np.zeros_like(v) for k,v in raw.items()}
        self.assertTrue(np.allclose(compare(raw,empty)["macro"],1.))
