import unittest
from experiments.ray93_eval import audit, generate, evaluate
from playground.decisions import decide
from playground.__main__ import models
from pathlib import Path


class Ray93(unittest.TestCase):
    def test_pairs(self):
        rows = iter(generate())
        labels = {}
        for (q,a),(s,b) in zip(rows,rows):
            self.assertEqual(a,b)
            self.assertEqual(len(a),11)
            mask = evaluate(a)
            self.assertNotIn(mask,(None,0,15))
            for text in (q,s):
                self.assertEqual(labels.setdefault(text,mask),mask)
        self.assertEqual(len(labels),40161)

    def test_held_out(self):
        self.assertEqual(len(audit()["wording"]),48)

    @unittest.skipUnless(Path(".ettin/config.json").exists(),"Needs local Ettin")
    def test_phrases(self):
        result = decide(dict(task="compare",question="rank first",other="finish first"),models)
        self.assertEqual([x["places"] for x in result["9.3"]],[[1],[1]])
        self.assertEqual(result["9.2"][1]["places"],[])
