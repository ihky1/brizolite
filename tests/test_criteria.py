import unittest
from collections import Counter

from brizolite.criteria import KNOWN, NOVEL, paired


class CriteriaTests(unittest.TestCase):
    def test_isolation_and_balance(self):
        seen = set()
        self.assertFalse(set(KNOWN) & set(NOVEL))
        for split, count in (("train", 4960), ("dev", 800), ("reword", 800), ("transfer", 960)):
            rows = list(paired(split))
            self.assertEqual(len(rows), count)
            cells = Counter()
            for a, b in zip(rows[::2], rows[1::2]):
                self.assertEqual(a["source"], b["source"])
                self.assertEqual(a["state"], b["state"])
                self.assertNotIn(a["state"], seen)
                seen.add(a["state"])
                key = a["template"]
                self.assertIn(key, NOVEL if split == "transfer" else KNOWN)
                cells[key, a["channel"], a["gold"][key], b["gold"][key]] += 1
                changed = {k for k, v in a["questions"][key].items() if b["questions"][key][k] != v}
                self.assertEqual(changed, {"instructions" if a["channel"]=="instruction" else "criteria"})
            self.assertEqual(len(cells), (3 if split=="transfer" else 5)*8)
            self.assertEqual(len(set(cells.values())), 1)

    def test_matched_wording(self):
        for a,b in zip(paired("control"), paired("reword"), strict=True):
            self.assertEqual(a["gold"], b["gold"])
            self.assertEqual(a["state"], b["state"])
            self.assertNotEqual(a["questions"], b["questions"])
