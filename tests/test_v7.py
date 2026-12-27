from pathlib import Path
import unittest
import torch

from brizolite.episodes import TRAIN,HELD,GRID,rule,evaluation
from brizolite.v7 import Nano7,RuleHead,render
from experiments.switch7 import PAIRS,cases
from experiments.v7 import pools,sample


class EpisodeTests(unittest.TestCase):
    def test_splits(self):
        self.assertFalse(set(TRAIN)&set(HELD))
        for known in (True,False):
            rows = list(evaluation(known))
            for (name,ids,y),(other,ids2,z) in zip(rows[::2],rows[1::2]):
                self.assertEqual((name,ids),(other,ids2))
                self.assertEqual(len(set(ids)),9)
                self.assertEqual(y,[int(rule(name,GRID[i])) for i in ids])
                self.assertEqual(z,[1-v for v in y])
                for k in (2,4,8):
                    self.assertEqual(sum(y[:k]),k//2)
        for k in (1,2,4):
            ids,y,t = sample(pools(),128,k)
            self.assertTrue(all(len(set(row))==2*k+1 for row in ids.tolist()))
            self.assertTrue((y.sum(1)==0).all())

    def test_switch(self):
        for pair in PAIRS:
            for ids,(a,b) in cases(*pair):
                self.assertEqual(len(set(ids)),9)
                self.assertNotEqual(a[-1],b[-1])
                self.assertEqual(sum(x!=y for x,y in zip(a[:-1],b[:-1])),4)

    def test_equivariance(self):
        head = RuleHead().eval()
        x,y = torch.randn(4,9,259),torch.randn(4,8)
        out = head(x,y)
        torch.testing.assert_close(out,-head(x,-y))
        torch.testing.assert_close(out,head(x[:,[7,6,5,4,3,2,1,0,8]],y.flip(1)),atol=2e-5,rtol=1e-4)
        for bad in ((1,2),(0,1,2),(13,1,2),(True,1,2)):
            with self.assertRaises(ValueError):
                render(bad)

    @unittest.skipUnless(Path(".ettin/config.json").exists(),"needs local encoder")
    def test_inference(self):
        from experiments.v7 import baseline
        import json
        torch.set_num_threads(2)
        m = Nano7()
        self.assertEqual(sum(p.numel() for p in m.model.parameters())+sum(p.numel() for p in m.head.parameters()),17031265)
        stats = json.loads(Path("checkpoints/nano-v7/results.json").read_text())["runs"]["17"]
        rows = list(evaluation())[:8]
        self.assertEqual(baseline(m.model,rows),stats["v66"][:8])
        for i,(_,ids,y) in enumerate(rows):
            demos = [(GRID[j],bool(v)) for j,v in zip(ids[:-1],y[:-1])]
            result = m.demonstrate(demos,GRID[ids[-1]])
            self.assertEqual(result["answer"]=="Yes",stats["trained"]["8"][i])
            with self.assertRaises(ValueError):
                m.demonstrate(demos,demos[0][0])
