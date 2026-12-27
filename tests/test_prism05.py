from unittest import TestCase
import torch

from experiments.prism05_data import (TRAIN, TEST, TRAIN_WORLDS, NEW_WORLDS,
                                      SIZES, LENGTHS, STATES, programs, examples,
                                      interventions, trace)
from experiments.vprism05 import causal_scores, scores


class WorldTests(TestCase):
    def test_capacity_blocks_downstream_effect(self):
        path = (("add",0,0,1), ("move",0,1,3), ("move",1,2,4))
        alt = (("remove",0,0,1),) + path[1:]
        self.assertEqual(trace((2,1,0,1),path),[(3,1,0,1),(0,4,0,1),(0,0,4,1)])
        self.assertEqual(trace((2,1,0,1),alt)[-1],(1,1,0,1))
        for p in (path,alt):
            self.assertEqual(trace((2,1,7,1),p)[-1][2],7)

    def test_disjoint_programs_and_states(self):
        self.assertFalse(set(TRAIN)&set(TEST))
        self.assertEqual(len(set(TRAIN+TEST)),4096)
        self.assertFalse(set(TRAIN_WORLDS)&set(NEW_WORLDS))
        held_states = {STATES[s] for s in TEST}
        for length in LENGTHS:
            seen = set(programs(length)) if length<=4 else set()
            if seen:
                self.assertEqual(len(seen),SIZES[length-1])
            for w in TRAIN_WORLDS+NEW_WORLDS:
                for _,s,p in examples(w,length):
                    self.assertIn(s,held_states)
                    self.assertEqual(len(p),length)
                    if length>1:
                        self.assertNotIn(p,seen)

    def test_balanced_interventions(self):
        for length in (2,3,4):
            seen = set(programs(length))
            for w in TRAIN_WORLDS+NEW_WORLDS:
                positive = 0
                for _,s,p,q,dst in interventions(w,length):
                    self.assertNotIn(p,seen)
                    self.assertNotIn(q,seen)
                    self.assertEqual(p[1:],q[1:])
                    self.assertNotEqual(p[0],q[0])
                    a,b = trace(s,p),trace(s,q)
                    self.assertNotEqual(a[0],b[0])
                    self.assertEqual(a[-2][dst],b[-2][dst])
                    positive += a[-1][dst]!=b[-1][dst]
                self.assertEqual(positive,128)

    def test_effect_is_not_exact_state(self):
        truth = torch.zeros(2,2,4,dtype=torch.long)
        truth[0,1,1] = 2
        slots = torch.tensor([1,3])
        self.assertEqual(causal_scores(truth,truth,slots)["exact"],1)
        result = causal_scores(truth+1,truth,slots)
        self.assertEqual(result["effect"],1)
        self.assertEqual(result["downstream"],0)
        self.assertEqual(causal_scores(torch.zeros_like(truth),truth,slots)["effect"],.5)
        initial = torch.zeros(2,4,dtype=torch.long)
        self.assertEqual(scores(initial,truth[:,1],initial)["changed"],0)
