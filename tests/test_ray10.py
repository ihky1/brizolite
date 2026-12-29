import unittest
from pathlib import Path
import numpy as np
from experiments.ray_v10 import batches, transitions, Universal
from experiments.ray10_eval import compare, TASKS
from experiments.prism07_data import POOL, FRESH


class Core10(unittest.TestCase):
    def test_schedule(self):
        order = batches()
        self.assertEqual(len(order),7814)
        ids = np.concatenate([idx for _,_,idx in order])
        np.testing.assert_array_equal(np.sort(ids),np.arange(2000000))
        for task,g,idx in order:
            self.assertEqual(g,dict(binary=1,ranking=4,action=8)[task])
            if g>1:
                group = idx.reshape(-1,g)
                self.assertTrue((group[:,0]%g==0).all())
                self.assertTrue((np.diff(group)==1).all())

    def test_split(self):
        self.assertFalse(set(POOL)&set(FRESH))
        self.assertNotEqual(list(transitions(5)),list(transitions(5,True)))

    def test_matching(self):
        x = dict(hits={k:[1,0] for k in TASKS},macro=.5)
        self.assertEqual(compare(x,x)['macro']['ci'],[0.,0.])

    @unittest.skipUnless(Path('runs/ettin68/pytorch_model.bin').exists(),'needs local 68M')
    def test_candidate_order(self):
        import torch
        torch.set_num_threads(1)
        net = Universal().load(parent=True)
        for n in (2,7):
            choices = [f'answer {i}' for i in range(n)]
            a,b = [net.choose('text','question',v) for v in (choices,choices[::-1])]
            np.testing.assert_allclose(a['logits'],b['logits'][::-1],atol=1e-5)
        with self.assertRaises(ValueError):
            net.choose('text','question',[])
