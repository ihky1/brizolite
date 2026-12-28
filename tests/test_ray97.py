import unittest
from pathlib import Path
import torch
from experiments.ray_v97 import Scaled,PATHS,teacher_loss,targets
from experiments.ray97_teacher import select,record
from experiments.ray96_data import generate


class Scaling(unittest.TestCase):
    def test_selection(self):
        rows = generate()
        chosen = select(rows)
        self.assertEqual(len(set(q for q,p in chosen)),4096)
        human = {q for i,(q,_) in enumerate(rows[:64000]) if i%40<4}
        self.assertFalse(human.intersection(q for q,p in chosen))

    def test_kd(self):
        x = torch.tensor([[10.,0.],[0.,10.],[0.,10.],[10.,0.]]*2)
        r = record("first or third",[1,3,9],x)
        soft,keep = targets([("first or third",[])]*5,[r])
        self.assertEqual(keep.tolist(),[False]*4+[True])
        b = torch.zeros(5,4,requires_grad=True)
        teacher_loss(b,soft,keep).backward()
        self.assertEqual(float(b.grad[:4].abs().sum()),0)
        self.assertLess(float(b.grad[-1,0]),0)
        self.assertEqual(float(teacher_loss(b.detach(),soft,~torch.ones(5,dtype=torch.bool))),0)

    @unittest.skipUnless(all(Path(v,"pytorch_model.bin").exists() for v in PATHS.values()),"Needs both Ettins")
    def test_matched(self):
        torch.set_num_threads(1)
        for size in PATHS:
            a = Scaled(size+"_base").eval()
            b = Scaled(size+"_qwen").eval()
            self.assertTrue(all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters(),strict=True)))
            self.assertEqual(a.predict(["finish first"]),b.predict(["finish first"]))

    def test_scoring(self):
        from experiments.ray97_eval import panels,intervals,PRIMARY
        from experiments.ray_v97 import ARMS
        sets,groups = panels()
        self.assertEqual(len(sets["medals"]),48)
        self.assertEqual(sum(len(sets[k]) for k in PRIMARY),368)
        runs = {arm:[{k:dict(correct=[arm.endswith("qwen")]*len(sets[k])) for k in PRIMARY}
                     for _ in range(3)] for arm in ARMS}
        result = intervals(runs,sets)
        self.assertEqual(result["kd17"],[1.,1.])
        self.assertEqual(result["size_base"],[0.,0.])
        self.assertEqual(result["interaction"],[0.,0.])

    def test_prism(self):
        import numpy as np
        from experiments.ray97_prism import scenes,rank_bits,planning
        self.assertEqual(len(list(scenes(4))),12)
        states = rank_bits(np.array([[[3,3,2,1],[1,2,3,4],[4,3,1,2]]]))
        self.assertEqual(states[0,0].tolist(),[1,2,4,8])
        target = np.array([[[0,0,0,1]]])
        valid = np.array([[[False,False,False,True]]])
        self.assertEqual(planning(states,[1],valid,target).tolist(),[1])
