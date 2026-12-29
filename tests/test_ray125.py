import unittest
import torch
from experiments.ray125_memory import World,SlotWriter,features,samples
from experiments.ray125_runtime import Session
from experiments.ray125_eval import panel,paired
from experiments.ray125_data import TASKS
import numpy as np


class MemoryTest(unittest.TestCase):
    def test_isolation(self):
        class Model:
            writer = SlotWriter()
        a,b = [Session(Model(),'Rules.',dict(key=1,passage=0)) for _ in range(2)]
        a.update('Please remove key')
        self.assertEqual(b.context(),'Rules. key: present. passage: absent.')
        before = b.world.snapshot()
        for cmd in ('Add unknown','Add key and passage','Do not remove key','Remove key. Add key.'):
            with self.assertRaises(ValueError):
                b.update(cmd)
        self.assertEqual(b.world.snapshot(),before)

    def test_permutation(self):
        w = SlotWriter()
        x = torch.tensor(features(['bag','pass'],'Add pass'))
        a = torch.tensor([1.,0.])
        self.assertTrue(torch.allclose(w(x,a).flip(0),w(x.flip(0),a.flip(0))))

    def test_generator(self):
        for x,a,b in samples(100,50):
            self.assertLessEqual(sum(u!=v for u,v in zip(a,b)),1)
            self.assertEqual(sum(sum(t[1] for t in s) for s in x),1)

    def test_scores(self):
        rows = {k:[('d','q',v) for v in [1,0]*80] for k in TASKS}
        report,hits = panel({k:np.tile([1.,0.],80) for k in TASKS},rows)
        self.assertEqual(report['macro'],1)
        self.assertEqual(report['science']['both'],80)
        self.assertEqual(paired(hits,hits)['ci'],[0.,0.])

    def test_acronym(self):
        world = World(SlotWriter(),['ID','key'],[1,0])
        self.assertIn('ID',world.apply('Remove id'))
        with self.assertRaises(ValueError):
            World(SlotWriter(),['id','ID'],[1,0])
