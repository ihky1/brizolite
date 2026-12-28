import unittest
import torch
from experiments.ray94_data import generate, fresh, evaluate
from experiments.ray_v94 import candidates, semantic_loss, objective, ARMS
from experiments.ray93_eval import audit, generate as previous, replay,v91


class SemanticLogic(unittest.TestCase):
    def test_split(self):
        old = audit()
        fresh_text = {q.lower().strip("!. ") for _,rows in fresh() for q,p in rows}
        for gen in (previous,replay,v91):
            self.assertFalse(fresh_text.intersection(q.lower().strip("!. ") for q,p in gen()))
        held = fresh_text|{q.lower().strip("!. ") for rows in old.values() for q,p in rows}
        rows = list(generate())
        self.assertEqual(len(rows),64000)
        self.assertFalse(held.intersection(q.lower().strip("!. ") for q,p in rows))
        for i in range(0,len(rows),8):
            for j in range(i,i+8,2):
                self.assertEqual(rows[j][1],rows[j+1][1])
            a,b = rows[i+4][1],rows[i+6][1]
            self.assertEqual(a[:2],b[:2])
            self.assertNotEqual(evaluate(a),evaluate(b))

    def test_scope(self):
        self.assertEqual(evaluate([5,1,7,8]),2)
        self.assertEqual(evaluate([5,1,8,7]),14)
        self.assertEqual(evaluate([5,1,10]),2)
        self.assertEqual(evaluate([5,1,9]),3)
        for _,rows in fresh():
            for a,b in zip(rows[::2],rows[1::2]):
                self.assertEqual(a[1],b[1])

    def test_loss(self):
        bank = candidates("cpu")
        self.assertLess(float(semantic_loss(bank[0].reshape(-1,5,11)*30,bank[1].argmax(1),bank).max()),.001)
        for arm in ARMS:
            s = torch.randn((8,4) if arm=="direct" else (8,11,11),requires_grad=True)
            loss = objective(s,torch.ones(8,11,dtype=torch.long),torch.ones(8,dtype=torch.long),
                             torch.arange(8)>=4,arm,bank,torch.ones(8,4))
            loss.backward()
            self.assertTrue(torch.isfinite(s.grad).all())

    def test_matched_outputs(self):
        from experiments.ray_v94 import Decomposer
        from pathlib import Path
        if not Path(".ettin/config.json").exists():
            self.skipTest("Needs local Ettin")
        torch.set_num_threads(1)
        for arm in ARMS:
            net = Decomposer(arm,17).eval()
            ids = net.tok(["finish first"],return_tensors="pt").input_ids
            with torch.no_grad():
                self.assertEqual(net(ids).shape,(1,4) if arm=="direct" else (1,11,11))

    def test_fresh_truth(self):
        for name,rows in fresh():
            for i in range(0,len(rows),4):
                _,p = rows[i]
                a,b = [{1},{2},{3},{4},{1,2},{3,4}][p[0]-1],[{1},{2},{3},{4},{1,2},{3,4}][p[1]-1]
                all_ranks = {1,2,3,4}
                expected = {"lists":(a|b,all_ranks-(a|b)),
                            "overlap":(a&b,a^b),"scope":(a-b,all_ranks-(a&b))}[name]
                self.assertNotEqual(*expected)
                for j,values in enumerate(expected):
                    mask = sum(1<<(v-1) for v in values)
                    self.assertEqual(mask,evaluate(rows[i+j*2][1]))
