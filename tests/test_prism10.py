from unittest import TestCase

import torch

from experiments.prism08_data import ABSTAIN, event, volumes
from experiments.prism08_demo import apply_event
from experiments.prism09_demo import Path, advance
from experiments.prism10_data import synthetic
from experiments.prism10_demo import Search
from experiments.vprism10 import Verify, options


def scores(op,src):
    def peak(n,i):
        return [0. if j==i else -10. for j in range(n)]
    return peak(16,op),peak(7,src),peak(7,src)


class LearnedVerification(TestCase):
    def test_paired_worlds(self):
        for length in (10,20):
            for a,b in zip(synthetic(17,8,length),synthetic(17,8,length,True),strict=True):
                self.assertEqual(a["initial_env"],b["initial_env"])
                before = volumes(a["initial_env"])
                self.assertEqual(len(a["utterances"]),length)
                for x,y in zip(a["utterances"],b["utterances"],strict=True):
                    self.assertNotEqual(x["instruction"],y["instruction"])
                    self.assertEqual(x["after_env"],y["after_env"])
                    after = volumes(x["after_env"])
                    self.assertEqual(apply_event(before,event(before,after)),after)
                    before = after

    def test_features(self):
        rows = options(["rg","y","","","","",""],"transfer first to third",scores(1,0))
        x = torch.tensor([r[3] for r in rows],dtype=torch.float32)
        self.assertEqual(Verify()(x).shape,(len(rows),2))
        self.assertTrue(torch.isfinite(x).all())

    def test_gate_and_baseline(self):
        search = Search.__new__(Search)
        search.head = lambda x: torch.full((len(x),2),-10.)
        paths = [Path(["","r","","","","",""]),Path(["r","","","","","",""],score=-.2)]
        values = [scores(6,0)]*2
        self.assertEqual(search.select(paths,"remove first",values,"v09"),advance(paths,values,"remove first"))
        self.assertEqual(search.select(paths,"remove first",values,"verify")[1],1)
        self.assertEqual(search.select(paths,"remove first",values,"full")[1],0)
        self.assertTrue(search.select(paths,"remove it",[scores(ABSTAIN,0)]*2,"full")[3])
