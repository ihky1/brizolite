import unittest
from pathlib import Path
from playground.__main__ import ranks,game


class Playground(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(ranks(["ppp","gg","rr",""]),[1,2,3,4])

    def test_validation(self):
        for state in (["x","","",""],["ppppp","","",""],["g"]):
            with self.assertRaises(ValueError):
                game(dict(state=state,target=0,rule="rank first"))

    @unittest.skipUnless(Path(".ettin/config.json").exists(),"Needs local Ettin")
    def test_first_move(self):
        d = dict(state=["ppp","gg","rr","y"],target=1,rule="rank first")
        out = game(d)
        self.assertEqual(out["allowed"],[1])
        self.assertFalse(out["current"]["match"])
        actual = game(dict(d,move=out["best"]))
        self.assertTrue(actual["match"])
        self.assertEqual(sum(map(len,actual["state"])),8)
        self.assertEqual(out["actions"][0]["pred"],actual)


class Decisions(unittest.TestCase):
    def test_bad_request(self):
        from playground.decisions import decide
        for docs in ([], [" "], ["a"*301], ["a","b"]):
            with self.assertRaises(ValueError):
                decide(dict(task="classification",question="Yes?",docs=docs),None)

    @unittest.skipUnless(Path(".ettin/config.json").exists(),"Needs local Ettin")
    def test_probes(self):
        from playground.decisions import decide
        from playground.__main__ import models
        self.assertEqual(decide(dict(task="rank",question="rank first"),models)["places"],[1])
        for task,docs in (("classification",["I love this!"]),("ranking",["Taxi","Bus","Bike"])):
            result = decide(dict(task=task,docs=docs,question="Is it positive?"),models)
            self.assertEqual(len(result["scores"]),len(docs))
            self.assertTrue(all(0 <= p <= 1 for p in result["scores"]))
