from collections import Counter
import unittest

from brizolite.data import validate
from brizolite.semantic51 import diverse, embedded, quartets


class Semantic51Tests(unittest.TestCase):
    def test_matched(self):
        forms = Counter()
        for before, after in zip(quartets(), diverse(), strict=True):
            for old, new in zip(before, after):
                validate(new)
                for key in ("id","questions","gold","source","split"):
                    self.assertEqual(old[key], new[key])
            a,b,c,d = after
            self.assertEqual(a["state"],b["state"])
            self.assertEqual(c["state"],d["state"])
            def facts(row):
                return row["state"].split(": ")[1].split(". ")
            changes = [y for x,y in zip(facts(a),facts(c)) if x!=y]
            self.assertEqual(len(changes),1)
            y, = changes
            form = "not" if " not " in y else "short" if "n't " in y else "other"
            forms[form]+=1
        self.assertEqual(forms,{"not":800,"short":400,"other":400})

    def test_new_scope(self):
        rows = [r for g in embedded() for r in g]
        self.assertEqual(len({r["id"] for r in rows}),192)
        for r in rows:
            validate(r)
            self.assertEqual(r["split"],"test")
            self.assertEqual(r["state"].count("It is "),2)
            self.assertNotIn(" not ",r["state"])
