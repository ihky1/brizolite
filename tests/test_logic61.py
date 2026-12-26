import unittest
from collections import Counter

from brizolite.logic61 import generate, rules, TRAIN, HELD, OPS


class Logic61Tests(unittest.TestCase):
    def test_truth_table(self):
        for a,b,expected in [(False,False,"00100001"),(False,True,"01101011"),
                             (True,False,"10001110"),(True,True,"11011001")]:
            self.assertEqual(''.join(str(int(v)) for v in rules(a,b)),expected)

    def test_partitions(self):
        train = list(generate())
        self.assertEqual(len(train),6400)
        self.assertTrue(TRAIN.keys().isdisjoint(HELD))
        states = {r["state"] for r in train}
        for split in ("seen","transfer","alternate"):
            rows = list(generate(split))
            self.assertEqual(len(set(r["id"] for r in rows)),2560)
            self.assertTrue(states.isdisjoint(r["state"] for r in rows))
            counts = Counter((r["domain"],r["op"]) for r in rows)
            self.assertEqual(len(counts),32)
            self.assertEqual(set(counts.values()),{80})
        for a,b in zip(generate("transfer"),generate("alternate"),strict=True):
            self.assertEqual((a["state"],a["gold"]),(b["state"],b["gold"]))
        for a,b in zip(train,generate(control=True),strict=True):
            self.assertEqual(a["state"],b["state"])
            self.assertIn(b["op"],("A","B","AND","OR"))

    def test_no_order_shortcut(self):
        for split in ("train","seen","transfer"):
            rows=list(generate(split))
            for group in zip(*[iter(rows)]*32,strict=True):
                self.assertEqual(len({r["state"] for r in group}),4)
                self.assertEqual([r["op"] for r in group],list(OPS)*4)
                for i in range(8):
                    self.assertEqual(len({r["questions"]["logic"]["instructions"] for r in group[i::8]}),1)
                    self.assertEqual({r["gold"]["logic"] for r in group[i::8]},{"true","false"})
