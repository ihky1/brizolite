import unittest
import torch
from experiments.ray96_data import generate,blind,norm,implicit
from experiments.ray_v96 import Abstract,contrast,distill,evaluate
from experiments.ray95_data import blind as previous
from experiments.ray94_data import fresh
from experiments.ray93_eval import audit


class Abstraction(unittest.TestCase):
    def test_data(self):
        rows = generate()
        self.assertEqual(len(rows),80000)
        held = {norm(q) for _,v in [*blind(),*previous(),*fresh(),*audit().items()] for q,p in v}
        self.assertFalse(held.intersection(norm(q) for q,p in rows))
        for i in range(64000,80000,4):
            self.assertEqual(rows[i][1],rows[i+1][1])
            self.assertEqual(evaluate(rows[i][1])^evaluate(rows[i+2][1]),15)
        for _,v in blind():
            self.assertEqual(len(v),48)

    def test_objectives(self):
        x = torch.eye(4,requires_grad=True)
        loss = contrast(x,torch.tensor([1,1,2,2]))
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        s = torch.randn(4,11,11,requires_grad=True)
        distill(s,torch.randn_like(s),torch.tensor([0,1,1,0])).backward()
        self.assertEqual(s.grad[0].abs().sum(),0)
        self.assertGreater(s.grad[1].abs().sum(),0)

    def test_model(self):
        torch.set_num_threads(1)
        net = Abstract()
        x = net.tok(["first","second"],return_tensors="pt",padding=True).input_ids
        s,b,bind,z = net(x,True)
        self.assertEqual(bind.shape,(2,4))
        self.assertEqual(len(net.predict(["finish first"])),1)
        self.assertLess(sum(p.numel() for p in net.parameters()),17000000)

    def test_teacher(self):
        from experiments.ray96_teacher import record,prompts
        q = "first or third"
        self.assertEqual(len(list(prompts(q))),8)
        x = torch.tensor([[10.,0.],[0.,10.],[0.,10.],[10.,0.]]*2)
        self.assertTrue(record(q,[1,3,9],x)["keep"])
        self.assertFalse(record(q,[1,3,8],x)["keep"])
        x[0] = x[1]
        self.assertFalse(record(q,[1,3,9],x)["keep"])
