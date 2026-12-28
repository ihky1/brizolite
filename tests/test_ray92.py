import unittest
from collections import Counter
import torch

from experiments.ray92_data import generate,evaluate,valid
from experiments.ray92_eval import panels
from experiments.ray_v92 import decode
from experiments.ray92_plan import choose


class Reasoning(unittest.TestCase):
    def test_splits(self):
        rows = list(generate())
        self.assertEqual(len(rows),64000)
        roots = Counter()
        for (q,p),(r,t) in zip(rows[::2],rows[1::2]):
            self.assertEqual(p,t)
            code = [x for x in p if x]
            self.assertTrue(valid(code))
            roots[code[-1]] += 1
        self.assertEqual(set(roots.values()),{8000})
        texts = {q for q,p in rows}
        for name,group in panels():
            self.assertFalse(any(q in texts for q,p in group))
            if name.startswith("depth"):
                self.assertTrue(all(not valid(p) for q,p in group))

                for q,p in group:
                    stack = []
                    for t in p:
                        if t<7:
                            stack.append(0)
                        elif t==7:
                            stack[-1]+=1
                        else:
                            stack.append(1+max(stack.pop(),stack.pop()))
                    self.assertEqual(stack,[int(name[-1])])

    def test_decoder(self):
        logits = torch.randn(50,11,11)
        for p in decode(logits):
            self.assertIsNotNone(evaluate(p))
        gold = torch.tensor([[1,2,9,0,0]])
        self.assertEqual(decode(torch.nn.functional.one_hot(gold,11).float()),gold.tolist())

    def test_planner(self):
        self.assertEqual(choose([None,["","rr","",""],["rr","","",""]],1,0),2)
