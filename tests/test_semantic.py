import unittest
from collections import Counter

from brizolite.semantic import TRAIN, UNSEEN, quartets


class SemanticTests(unittest.TestCase):
    def test_scoped_negation(self):
        self.assertTrue(TRAIN.keys().isdisjoint(UNSEEN))
        seen = set()
        for test, n in [(False,1600), (True,480)]:
            data = list(quartets(test))
            self.assertEqual(len(data), n)
            frequencies = Counter()
            for a,b,c,d in data:
                key = a["template"]
                self.assertEqual(len({r["source"] for r in (a,b,c,d)}), 1)
                self.assertEqual(a["state"], b["state"])
                self.assertEqual(c["state"], d["state"])
                self.assertEqual(a["questions"], c["questions"])
                self.assertEqual(b["questions"], d["questions"])
                self.assertNotEqual(a["questions"], b["questions"])
                self.assertEqual(a["gold"][key], "true")
                self.assertEqual(c["gold"][key], "false")
                self.assertEqual(b["gold"], d["gold"])
                self.assertEqual(c["state"].count(" not "), 1+a["state"].count(" not "))
                self.assertTrue(any(c["state"][:i]+c["state"][i+4:]==a["state"]
                                    for i in range(len(c["state"])) if c["state"].startswith(" not ",i)))
                self.assertFalse(seen.intersection([a["state"],c["state"]]))
                seen.update([a["state"],c["state"]])
                frequencies[key,b["gold"][key]] += 1
            self.assertEqual(set(frequencies.values()), {80})

    def test_prefix_partition(self):
        def prefixes(groups):
            return [group[0]["state"].split(": ", 1)[0] for group in groups]
        train = prefixes(quartets())
        test = prefixes(quartets(True))
        self.assertTrue(set(train).isdisjoint(test))
        for values in (train, test):
            orders = [tuple(values[i:i+160]) for i in range(0,len(values),160)]
            self.assertEqual(len(set(orders)), len(orders))
            self.assertTrue(all(len(set(order))==160 for order in orders))
