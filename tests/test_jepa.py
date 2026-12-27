from unittest import TestCase
import torch
from experiments.jepa.pilot import worlds,rows
from experiments.jepa.model import Transition


class JepaTests(TestCase):
    def test_worlds(self):
        splits = worlds()
        self.assertFalse(set(splits["train"]) & set(splits["known"]))
        self.assertFalse({x for t in splits["train"] for x in t} &
                         {x for t in splits["fresh"] for x in t})
        data = rows(splits["fresh"])
        self.assertEqual(len(data),1440)
        changed = data[:,3:6]!=data[:,8:]
        self.assertEqual(changed.sum().item(),960)
        self.assertFalse(changed[torch.arange(3)[None]!=data[:,6:7]].any())

    def test_order(self):
        net = Transition()
        x = torch.randn(4,3,256)
        cmd = torch.randn(4,256)
        out = net(x,x,cmd,cmd)
        rev = x.flip(1)
        torch.testing.assert_close(out.flip(1),net(rev,rev,cmd,cmd))
