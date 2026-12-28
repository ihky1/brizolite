from unittest import TestCase
import torch

from experiments.prism08_data import event, inventory, contrasts, ABSTAIN, history
from experiments.prism08_demo import apply_event
from experiments.prism08_guard import unresolved
from experiments.vprism08 import request, decode, choose


class LanguageTests(TestCase):
    def test_only_observable_inputs(self):
        row = dict(text="Remove one.",past="Last action",objects=["first red","second green"])
        prompt,groups = request(row)
        self.assertEqual([prompt[i:j] for i,j in groups],[row["text"],*row["objects"]])
        self.assertEqual(request(row),request(dict(row,label=[6,0,0],after_env="secret")))
        self.assertNotIn("Last action",request(row,False)[0])

    def test_events(self):
        start = ["rg","y","","ppp","gggg","",""]
        for act in ([1,0,1],[6,0,0],[11,3,3],[12,4,4],[13,0,0]):
            changed = apply_event(start,act)
            self.assertEqual(event(start,changed),act)
        self.assertIsNone(apply_event(start,[1,0,4]))
        self.assertIsNone(apply_event(start,[ABSTAIN,0,0]))
        self.assertEqual(start[0],"rg")

    def test_context_controls(self):
        pair = list(contrasts(True))[:5]
        self.assertEqual(pair[0]["text"],pair[1]["text"])
        self.assertEqual(pair[0]["objects"],pair[1]["objects"])
        self.assertNotEqual(pair[0]["past"],pair[1]["past"])
        self.assertNotEqual(pair[0]["label"],pair[1]["label"])
        for row in pair:
            self.assertEqual(unresolved(row["text"],row["objects"],row["past"]),row["label"][0]==ABSTAIN)

    def test_selector_and_threshold(self):
        objects = inventory(["rr","rr","","","","",""])
        self.assertTrue(unresolved("Remove one from it",objects,""))
        self.assertFalse(unresolved("Remove one from it",objects,history("first",[6,0,0])))
        self.assertTrue(unresolved("Drain the red beaker",objects,""))
        self.assertFalse(unresolved("Drain the first red beaker",objects,""))
        gold = [{"label":[6,0,0]} for _ in range(10)]
        preds = [dict(pred=[6,0,0],confidence=.8,bad=False)]*7+[dict(pred=[7,0,0],confidence=.2,bad=False)]*3
        self.assertGreater(choose(gold,preds),.2)

    def test_reject_self_transfer(self):
        op = torch.zeros(1,16)
        op[0,1]=1.
        _,_,bad = decode(op,torch.zeros(1,2,7))
        self.assertTrue(bool(bad[0]))
