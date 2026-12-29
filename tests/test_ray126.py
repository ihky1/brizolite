import ast
import inspect
import unittest
import torch
from experiments import ray_v126 as run
from experiments.ray126_data import memory


class RouteTest(unittest.TestCase):
    def test_calls(self):
        tree = ast.parse(inspect.getsource(run.main))
        calls = [node for node in ast.walk(tree) if isinstance(node,ast.Call)
                 and isinstance(node.func,ast.Name) and node.func.id=='fit']
        self.assertEqual(len(calls),2)
        for node in calls:
            inspect.signature(run.fit).bind(*node.args)
        self.assertIn("labels('edits')",[ast.unparse(c.args[2]) for c in calls])

    def test_language(self):
        rows = memory(True)
        self.assertEqual(len(rows),96)
        self.assertFalse(set(rows)&set(memory(False)))
        self.assertEqual(run.language_head()(torch.zeros(5,1024)).shape,(5,3))

    def test_blind(self):
        router = run.Router().eval()
        x = torch.randint(0,10000,(9,192))
        x[:,100:] = -1
        self.assertTrue(torch.allclose(router(x).flip(0),router(x.flip(0)),atol=1e-5))

    def test_mix(self):
        p = torch.tensor([[.9,.05,.05],[.6,.3,.1],[.9,.05,.05]])
        y = torch.tensor([[1.,0.,0.],[1.,0.,0.],[.5,0.,0.]])
        got = run.combine(p,y)
        self.assertEqual(got['extra'].tolist(),[False,True,True])
        self.assertAlmostEqual(got['confidence'][1].item(),2/3,places=5)
        self.assertEqual(got['hard'].tolist(),[1.,1.,.5])
