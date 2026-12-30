import unittest
from experiments.ray153_scenes import probe
from experiments.ray153_features import fidelity,lessons,encode
from experiments.ray_v153 import checker,selector,decide,available,torch
from experiments.ray152_data import read


class SemanticRouting(unittest.TestCase):
    def test_role_swap(self):
        rows = list(probe())
        self.assertEqual(len(rows),320)
        for i in range(0,len(rows),4):
            a,b,c,d = rows[i:i+4]
            self.assertEqual(a[3],c[3])
            self.assertEqual(a[4],b[4])
            self.assertEqual(c[4],d[4])
            self.assertEqual(a[4]==c[4],a[0]=='uncertain')
            self.assertNotEqual(a[1],c[1])

    def test_corruption(self):
        ok = fidelity('Who carried the bag?','Jo','Jo carried the bag.')
        for text in ['Bo carried the bag.','Jo never carried the bag.','Jo carried the key.']:
            self.assertNotEqual(ok,fidelity('Who carried the bag?','Jo',text))
        self.assertFalse(set(lessons(True)) & set(lessons(False)))

    def test_preselection(self):
        matrix = read('checkpoints/ray-v15.2/templates.json')
        result = encode('Jo left first.','Who left first?',['Lee','Jo'],matrix)
        _,k,c,x = result
        self.assertEqual((len(x),len(c[0])),(146,12))
        check,router = checker(),selector()
        fn = lambda:decide(torch.tensor(x,dtype=torch.float32),torch.tensor(c,dtype=torch.float32),k,check,router)
        self.assertEqual(fn(),fn())
        self.assertEqual(int(available(torch.tensor([[1.,0.,99.]]),torch.tensor([False])).argmax()),0)
