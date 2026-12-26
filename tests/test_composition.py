from collections import Counter
import unittest

from brizolite.composition import generate, HELD


class CompositionTests(unittest.TestCase):
    def test_combinations(self):
        def worlds(split):
            rows = list(generate(split))
            states = set()
            frequencies = Counter()
            for group in zip(*[iter(rows)]*4,strict=True):
                a,b,c,d = group
                self.assertEqual(len({r['state'] for r in group}),1)
                self.assertEqual(a["pair"] in HELD,split!="train" and split!="rooms")
                state = {fact.split()[1]:fact.endswith(' on') for fact in a["state"][:-1].split('. ')}
                self.assertEqual(sum(state.values()),2)
                states.add(frozenset(state))
                x,y = [state[r["questions"]["logic"]["instructions"].split()[2]] for r in (a,b)]
                frequencies[a["pair"],x,y]+=1
                u = not y if split=="nested" else y
                self.assertEqual([r["gold"]["logic"]=="true" for r in group],[x,y,x and u,x or u])
            self.assertEqual(set(frequencies.values()),{10 if split=="train" else 20})
            return states
        train = worlds("train")
        for split in ("pairs","rooms","nested","wording"):
            self.assertTrue(train.isdisjoint(worlds(split)))

    def test_control(self):
        for r,t in zip(generate(),generate(atomic=True),strict=True):
            self.assertEqual(r["state"],t["state"])
            self.assertEqual(r["id"],t["id"])
            self.assertEqual(t["gold"]["logic"]=="true",
                             t["questions"]["logic"]["instructions"].split()[2]+" light is on." in t["state"])
