"""Statistical checks without a checkpoint or GPU."""
from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("numpy"), "install requirements.txt for bootstrap tests")
class PairedTests(unittest.TestCase):
    def test_matched_corrections_and_losses(self):
        from experiments.paired_v3 import paired_deltas

        rows = [dict(id=str(i), source=i//2, template="f", gold={"f": y})
                for i,y in enumerate("0100")]

        def predict(bits):
            return {str(i): {"f": {v: float(v==bit) for v in "01"}}
                    for i, bit in enumerate(bits)}

        old, new = predict("0000"), predict("0110")
        result = paired_deltas(rows, [old]*3, [new]*3)
        self.assertEqual(result["accuracy"]["sources"], 2)
        self.assertEqual(result["accuracy"]["corrected"], 3)
        self.assertEqual(result["accuracy"]["lost"], 3)
        self.assertEqual(result["accuracy"]["delta"], 0)
        self.assertEqual(result["change"]["ci95"], [1., 1.])
        self.assertEqual(result["stable"]["ci95"], [-1., -1.])
        with self.assertRaises(ValueError):
            paired_deltas(rows, [old], [new, new])
