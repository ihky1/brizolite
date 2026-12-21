import itertools
import json
import math
import unittest

from brizolite.baselines import fit
from brizolite.data import EDITS, NULL, SPLITS, generate, labels, questions, validate
from brizolite.metrics import check, evaluate, rps, winner
from brizolite.reference import read


class DataTests(unittest.TestCase):
    def test_partitions(self):
        seen, owners, families = set(), {}, {}
        for split in SPLITS:
            rows = list(generate(split))
            self.assertEqual(len(rows), 960 if split == "train" else 160)
            for r in rows:
                validate(json.loads(json.dumps(r)))
                self.assertNotIn(r["id"], seen)
                seen.add(r["id"])
                for key in ("source", "template", "state"):
                    self.assertEqual(owners.setdefault((key, r[key]), split), split)
                families.setdefault(r["source"], set()).add(r["edit"])
        self.assertEqual(len(families), 200)
        for group in families.values():
            self.assertEqual(group, set(EDITS))

    def test_edits(self):
        rows = list(generate("dev"))
        for base, flip, deletion, distractor, reword, omit, unknown, outside in zip(*[iter(rows)]*8):
            self.assertNotEqual(base["gold"]["refund"], flip["gold"]["refund"])
            self.assertEqual(deletion["gold"]["refund"], "false")
            self.assertEqual(base["gold"], distractor["gold"])
            self.assertEqual(base["state"], reword["state"])
            self.assertEqual(base["gold"], reword["gold"])
            self.assertNotIn(base["gold"]["queue"], omit["questions"]["queue"]["criteria"])
            for r in omit, unknown, outside:
                self.assertEqual(r["gold"]["queue"], NULL)
            for r in flip, deletion, distractor, reword, omit, unknown, outside:
                self.assertEqual(base["gold"]["urgency"], r["gold"]["urgency"])

    def test_invalid_gold_scale_and_offsets(self):
        for mutation in (lambda r: r["gold"].update(refund=NULL),
                         lambda r: r["questions"]["urgency"]["values"].update(high=0),
                         lambda r: r["evidence"].update(queue=[0, 10000])):
            row = next(generate("train"))
            mutation(row)
            with self.assertRaises(ValueError):
                validate(row)

    def test_train_only(self):
        with self.assertRaises(ValueError):
            fit(generate("dev"), "prior")


class MetricTests(unittest.TestCase):
    def test_perfect_and_wrong(self):
        rows = list(itertools.islice(generate("dev"), 8))
        preds = {r["id"]: {k: {a: int(a == r["gold"][k]) for a in labels(q)}
                           for k, q in r["questions"].items()} for r in rows}
        report = evaluate(rows, preds)
        self.assertEqual(report["macro"], dict(accuracy=1, nll=0, brier=0, ece=0))
        self.assertEqual(report["pairs"]["flip/refund/required_success"]["rate"], 1)
        preds[rows[1]["id"]]["refund"] = {"true": .25, "false": .75}
        report = evaluate(rows, preds)
        refund = report["tasks"]["refund"]
        self.assertAlmostEqual(refund["nll"], math.log(4)/8)
        self.assertAlmostEqual(refund["brier"], 2*.75**2/8)
        self.assertAlmostEqual(refund["ece"], .75/8)
        self.assertEqual(refund["risk_coverage"][-1]["acceptance"], 7/8)
        self.assertEqual(report["pairs"]["flip/refund/required_success"]["rate"], 0)

    def test_ordinal(self):
        q = questions()["urgency"]
        p = {"high": 1, "low": 0, "normal": 0}
        self.assertEqual(rps(q, p, "low"), 1)
        self.assertEqual(rps(q, p, "normal"), .5)

    def test_bad_probs(self):
        for x in (-1, float("nan"), .6):
            with self.assertRaises(ValueError):
                check({"true": x, "false": .5}, questions()["refund"])


def probe(tokens, schema):
    return len(schema[2]) / 10 - len(tokens) + (schema[3] or 0)


class StructuralTests(unittest.TestCase):
    def test_permutations_isolation_slicing_and_truncation(self):
        qs = questions()
        expected = read("one two", qs, probe)
        for key, q in qs.items():
            for perm in itertools.permutations(q["criteria"].items()):
                single = {key: dict(q, criteria=dict(perm))}
                actual = read("one two three", single, probe, width=1, budget=2)
                self.assertEqual(actual[key], expected[key])
                check(actual[key], q)

    def test_cache(self):
        qs, cache = questions(), {}
        expected = read("x", qs, probe, cache=cache)
        self.assertEqual(read("x", qs, self.fail, cache=cache), expected)
        for state, rev in [("x y", "v1"), ("x", "v2")]:
            read(state, qs, probe, revision=rev, cache=cache)
        self.assertEqual(len(cache), 24)
        qs["queue"]["criteria"]["billing"] = "new text"
        self.assertNotEqual(read("x", qs, probe, cache=cache), expected)

    def test_iia_and_coverage(self):
        qs = questions()
        before = read("x", qs, probe)["queue"]
        qs["queue"]["criteria"]["extra"] = "x"
        after = read("x", qs, probe)["queue"]
        self.assertEqual(before[NULL], after[NULL])
        for p in (before, after):
            self.assertAlmostEqual(p["access"]/p["billing"], before["access"]/before["billing"])

    def test_duplicate_and_rename(self):
        qs = questions()
        c = qs["queue"]["criteria"]
        before = read("x", qs, probe)["queue"]
        c["a"] = c.pop("access")
        self.assertEqual(read("x", qs, probe)["queue"]["a"], before["access"])
        c["b"] = c["a"]
        after = read("x", qs, probe)["queue"]
        self.assertEqual(after["a"], after["b"])
        self.assertEqual(winner({"b": .5, "a": .5}), "a")

    def test_baselines(self):
        for method in ("prior", "tfidf"):
            predict = fit(generate("train"), method)
            qs = questions()
            p = predict("Please refund me", qs)
            q = qs["queue"]
            q["criteria"] = dict(reversed(q["criteria"].items()))
            single = predict("Please refund me", {"queue": q})["queue"]
            for k, v in single.items():
                self.assertAlmostEqual(v, p["queue"][k])
