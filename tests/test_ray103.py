import unittest
from pathlib import Path
import numpy as np
import torch
from experiments.ray103_data import SLICES,selected
from experiments.ray103_jev import cases
from experiments.ray_v103 import schedule,Unified,E5
from experiments.ray103_eval import stats


class TransferChecks(unittest.TestCase):
    def test_schedule(self):
        chunks = list(selected())
        self.assertEqual(len(np.unique(np.concatenate(chunks))),640000)
        for (_,_,n,g),a in zip(SLICES,chunks):
            self.assertEqual(len(a),n)
            if g>1:
                self.assertTrue((np.diff(a.reshape(-1,g),axis=1)==1).all())
        order = schedule(SLICES,np.random.default_rng(17))
        np.testing.assert_array_equal(np.sort(np.concatenate([v for _,v in order])),np.arange(640000))

    def test_pairs(self):
        rows = list(cases())
        self.assertEqual(len({r['id'] for r in rows}),96)
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertEqual(a['question'],b['question'])
            self.assertNotEqual(a['context'],b['context'])
        gold = np.array([r['y'] for r in rows])
        self.assertEqual(stats(gold,rows)['paired'],1)
        self.assertEqual(stats(gold*0,rows)['paired'],0)

    @unittest.skipUnless(E5.exists(),'requires E5')
    def test_shared(self):
        torch.set_num_threads(1)
        model = Unified().eval()
        self.assertIsNone(model.judgment.core)
        self.assertTrue(all(not p.requires_grad for p in model.judgment.parameters()))
        self.assertEqual(len(model.infer(['First or fourth'])),1)
        self.assertEqual(len(model.score([('a','b')],'action')),1)
        self.assertEqual(len(model.choose('a','b',['one','two','three'])['logits']),3)
