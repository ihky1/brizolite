from unittest import TestCase
import torch

from experiments.prism08_data import ABSTAIN, event
from experiments.prism09_data import questions, recolor
from experiments.prism09_demo import Path, legal, advance
from experiments.vprism09 import combine


def scores(op, source):
    def peak(n, i):
        return [0. if j == i else -20. for j in range(n)]
    return peak(16,op),peak(7,source),peak(7,source)


class Corrections(TestCase):
    def test_padding_preserves_labels(self):
        def tensors(n):
            return [torch.ones(2,n)]*3 + [torch.ones(2,3)]
        for a,b in [(100,103),(103,100)]:
            out = combine(tensors(a),tensors(b))
            self.assertEqual([x.shape[1] for x in out],[103,103,103,3])
            self.assertEqual(out[1].sum().item(),406)

    def test_recolor_does_not_change_roles_or_brown(self):
        r = dict(text="Red to brown",past="green",objects=["first 2 red brown"],label=[1,0,1])
        new = recolor(r,1)
        self.assertEqual(new["objects"],["first 2 yellow brown"])
        self.assertEqual(new["text"],"yellow to brown")
        self.assertEqual(new["past"],"orange")
        self.assertEqual(new["label"],r["label"])

    def test_controls(self):
        ambiguous,pronoun,resolved,unique = questions(1)
        self.assertEqual(ambiguous["text"],unique["text"])
        self.assertEqual(pronoun["text"],resolved["text"])
        self.assertEqual(pronoun["objects"],resolved["objects"])
        self.assertEqual(pronoun["label"][0],ABSTAIN)
        self.assertEqual(resolved["label"],unique["label"])

    def test_legal_transitions(self):
        state = ["rg","","pppp","b","o","yy","rrr"]
        for act,nxt in legal(state):
            self.assertEqual(event(state,nxt),act)

    def test_revision_and_abstention(self):
        wrong = Path(["","r","","","","",""])
        right = Path(["r","","","","","",""],score=-.3)
        paths,rank,invalid,q = advance([wrong,right],[scores(6,0)]*2,"drain first")
        self.assertEqual(rank,1)
        self.assertTrue(invalid)
        self.assertIsNone(q)
        self.assertEqual(paths[0].state,[""]*7)
        self.assertEqual(right.state[0],"r")
        paths,_,_,q = advance([right],[scores(ABSTAIN,0)],"drain it")
        self.assertEqual(paths,[])
        self.assertIn("?",q)
        self.assertEqual(right.state[0],"r")

    def test_no_unsupported_repair(self):
        result = advance([Path([""]*7)],[scores(6,0)],"drain first")
        self.assertFalse(result[0])
        self.assertTrue(result[3])
