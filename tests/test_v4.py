import json
from collections import Counter
import unittest

from brizolite.corpus_v4 import ROOT, contrast, norm
from brizolite.criteria import paired
from brizolite.data import validate


class CorpusV4Tests(unittest.TestCase):
    def test_contrasts(self):
        seen = set()
        groups = Counter()
        for row in contrast(seen):
            validate(row)
            groups[row["source"]] += 1
            q, = row["questions"].values()
            y, = row["gold"].values()
            if row["edit"] == "base":
                bits, axis, inverse = 0,0,0
            else:
                bits, axis, inverse = map(int, row["edit"].split("-"))
            self.assertEqual(y in ("true", "yes"), bool((bits >> axis)&1) != bool(inverse))
            self.assertIn(q["type"], ("noul","choice"))
        self.assertEqual(len(seen), 7500)
        self.assertEqual(len(groups), 1875)
        self.assertEqual(set(groups.values()), {16})

    @unittest.skipUnless((ROOT/"train.jsonl").exists(), "generate licensed samples first")
    def test_mixed_corpus(self):
        with (ROOT/"train.jsonl").open() as f:
            rows = [json.loads(s) for s in f]
        self.assertEqual(len(rows), 50000)
        self.assertEqual(len({(norm(r["state"]), json.dumps(r["questions"],sort_keys=True))
                              for r in rows}), 50000)
        self.assertEqual(sum(r["licence"] == "CC-BY-4.0" for r in rows), 10040)
        self.assertEqual(sum(r["annotator"] == "contrast" for r in rows), 30000)
        self.assertTrue(all(r["split"]=="train" for r in rows))
        with (ROOT/"real.jsonl").open() as f:
            test = [json.loads(s) for s in f]
        self.assertEqual(Counter(r["template"] for r in test), {"banking":500, "reviews":300})
        for split in ("control", "reword", "transfer", "dev"):
            test.extend(paired(split))
        self.assertFalse({norm(r["state"]) for r in test} & {norm(r["state"]) for r in rows})
