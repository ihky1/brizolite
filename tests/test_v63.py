import unittest
from collections import Counter

from experiments.probe63 import probes
from experiments.v63 import EPOCHS, SEEDS, batches


class ScalingTests(unittest.TestCase):
    def test_matched_probes(self):
        rows = list(probes())
        self.assertEqual(len(rows),768)
        self.assertEqual(len({r["id"] for r in rows}),768)
        for simple,extra in zip(rows[::2],rows[1::2],strict=True):
            self.assertEqual(simple["gold"],extra["gold"])
            self.assertEqual(simple["questions"],extra["questions"])
            facts = extra["state"].split(". ")
            self.assertEqual(len(facts),4)
            self.assertEqual(len(simple["state"].split(". ")),2)
            for fact in simple["state"].split(". "):
                self.assertIn(fact,extra["state"])
        self.assertEqual(Counter(r["gold"]["logic"] for r in rows),{"true":384,"false":384})

    def test_schedule(self):
        bank = list(range(12800))
        for seed in SEEDS:
            for step in range(1,EPOCHS+1):
                order = list(batches(bank,seed,step))
                self.assertEqual(len(order),200)
                self.assertEqual(sorted(i for batch in order for i in batch),bank)
                self.assertEqual(order,list(batches(bank,seed,step)))
