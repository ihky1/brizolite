import unittest
from pathlib import Path
import torch
from experiments.ray95_data import blind, generate, norm, previous, explicit
from experiments.ray94_data import fresh
from experiments.ray93_eval import audit, generate as v93, replay, v91
from experiments.ray_v95 import Hybrid, ARMS, combine, consistency, candidates, evaluate


class HybridTests(unittest.TestCase):
    def test_isolation(self):
        rows = generate()
        novel = {norm(q) for _,v in blind() for q,p in v}
        self.assertEqual(len(novel),112)
        for gen in (v91,replay,v93,previous):
            self.assertFalse(novel.intersection(norm(q) for q,p in gen()))
        held = novel | {norm(q) for _,v in [*fresh(),*audit().items()] for q,p in v}
        self.assertFalse(held.intersection(norm(q) for q,p in rows))
        self.assertEqual(len(rows),64000)
        for (_,a),(_,b) in zip(rows[::2],rows[1::2]):
            self.assertEqual(a,b)
        for _,v in blind():
            for i in range(0,len(v),4):
                self.assertEqual(v[i][1],v[i+1][1])
                self.assertNotEqual(evaluate(v[i][1]),evaluate(v[i+2][1]))

    def test_filter(self):
        self.assertTrue(explicit("swap the 3rd and first",[1,3]))
        self.assertFalse(explicit("first from the right",[1]))
        self.assertFalse(explicit("move this",[2]))

    def test_abstain(self):
        self.assertEqual(combine([1],[.99,.01,.01,.01],.95,.99)["answer"],1)
        self.assertIsNone(combine([1],[.01,.99,.01,.01],.95,.99)["answer"])
        self.assertEqual(combine([1],[.01,.99,.01,.01],.4,.99)["forced"],2)
        self.assertEqual(combine([1,1,10],[.01]*4,.9,.99)["answer"],0)

    def test_consistency(self):
        s = torch.randn(4,11,11,requires_grad=True)
        b = torch.randn(4,4,requires_grad=True)
        consistency(s,b,torch.arange(4)>=2,candidates("cpu")).backward()
        for x in (s,b):
            self.assertEqual(x.grad[:2].abs().sum(),0)
            self.assertGreater(x.grad[2:].abs().sum(),0)

    @unittest.skipUnless(Path(".ettin/config.json").exists(),"Needs local Ettin")
    def test_shared_pass(self):
        torch.set_num_threads(1)
        net = Hybrid().eval()
        calls = []
        net.base.register_forward_hook(lambda *args:calls.append(1))
        self.assertEqual(len(net.predict(["finish first","place last"])),2)
        self.assertEqual(len(calls),1)
