from itertools import permutations
from unittest import TestCase

import torch

from experiments.prism03_data import WORLDS
from experiments.prism05_data import NEW_WORLDS, examples, render, trace
from experiments.prism06_data import NAMES, SHAPES, paired_rows, parse
from experiments.vprism06 import World, objective


class AbstractWorldTests(TestCase):
    def test_exact_binding(self):
        names,s,actions = parse("room: a1 2, a11 0, a 1, b 4. Move 3 from a11 to a. Add 2 to b.")
        self.assertEqual(actions,[(2,1,2),(5,3,3)])
        self.assertEqual(s,(2,0,1,4))
        for bad in ("Add 3 to a.","Move 1 from a to a.","Add 1 to c."):
            with self.assertRaises(ValueError):
                parse("room: a 1, b 2, d 3, z 4. "+bad)
        with self.assertRaises(ValueError):
            parse("room: a 1, a 2, d 3, z 4. Add 2 to a.")
        for w in NEW_WORLDS:
            self.assertFalse(set(WORLDS[w][1].split()) & set(NAMES))
            for row in examples(w,4):
                _,s,acts = parse(render(*row))
                self.assertEqual(s,row[1])
                self.assertEqual([(a,b) for _,a,b in acts],[(a,b) for _,a,b,_ in row[2]])

    def test_aligned_intermediate_labels(self):
        for length in range(1,5):
            data = list(paired_rows(length,256,17))
            for x,y in zip(data[::2],data[1::2]):
                self.assertEqual(x[0],y[0])
                self.assertNotEqual(x[1][0],y[1][0])
                self.assertEqual(x[1][1:],y[1][1:])
                for s,actions,labels in (x,y):
                    ops = [(SHAPES[k].split()[0].lower(),a,b,int(SHAPES[k].split()[1]))
                           for k,a,b in actions]
                    self.assertEqual(trace(s,ops),labels)

    def test_equivariance(self):
        bank = torch.randn(8,256)
        codes = torch.randn(8,256)
        orders = torch.tensor(list(permutations(range(4))))
        state = torch.tensor([2,4,0,6])[orders]
        args = torch.tensor([[2,0,1],[0,1,2],[5,3,3]]).repeat(24,1,1)
        args[:,:,1:] = orders.argsort(1)[:,None,:].expand(-1,3,-1).gather(-1,args[:,:,1:])
        for arm in ("ce","jepa"):
            model = World(arm,bank)
            raw,_ = model(codes,state,args)
            expected = raw[0].unsqueeze(0).expand(24,-1,-1,-1).gather(
                2,orders[:,None,:,None].expand_as(raw))
            torch.testing.assert_close(raw,expected)

    def test_intermediate_and_paired_loss(self):
        y = torch.zeros(2,2,4,dtype=torch.long)
        raw = torch.zeros(2,2,4,8)
        probs = raw.softmax(-1)
        base = objective("ce",raw,probs,y,None)
        y[0,0,1] = 1
        self.assertGreater(objective("ce",raw,probs,y,None),base)
