import json
import unittest
from collections import Counter
from pathlib import Path

from brizolite.corpus import TRAIN, TRANSFER, records


class CorpusTests(unittest.TestCase):
    def test_exact_export_and_no_overlap(self):
        rows = list(records())
        self.assertTrue(set(TRAIN).isdisjoint(TRANSFER))
        for split, tasks, n in [("train", TRAIN, 500), ("dev", TRAIN, 50), ("test", TRANSFER, 100)]:
            actual = [json.loads(line) for line in Path(f"data/nano/{split}.jsonl").read_text().splitlines()]
            self.assertEqual(actual, [r for r in rows if r["split"] == split])
            self.assertEqual(Counter(r["template"] for r in actual), {t:n for t in tasks})
        for key in ("id", "state"):
            self.assertEqual(len({r[key] for r in rows}), len(rows))
