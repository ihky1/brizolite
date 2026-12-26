import json
import unittest

from inspector.__main__ import ROOT, MODELS, inspect


@unittest.skipUnless((ROOT/".ettin/config.json").exists(), "Requires local Ettin")
class InspectorTests(unittest.TestCase):
    def test_trace(self):
        state = "Please do not refund me. Send me a replacement."
        expected = json.loads((ROOT/"checkpoints/nano-v5/example.json").read_text())
        for key,(version,kind,path) in MODELS.items():
            if path.stem.endswith(("-29","-43")):
                continue
            with self.subTest(key=key):
                row = inspect(dict(model=key,state=state,type="noul",
                                   question="Does the author ask for a refund?", options=["Yes","No"]))
                if version == "5":
                    ref = expected[f"contrast-{kind}-17"][state]["refund"]
                    self.assertAlmostEqual(row["probs"][0], ref, places=4)
                self.assertAlmostEqual(sum(row["probs"]),1,places=5)
                self.assertEqual(len(row["paths"]),2 if kind=="joint" else 3)
                layers,heads,width = (19,8,512) if version=="6.3 68M" else (7,4,256)
                for block in row["paths"]:
                    self.assertEqual(len(block["vectors"]),layers+2)
                    self.assertEqual(len(block["vectors"][0][0]),width)
                    self.assertEqual(len(block["attention"]),layers)
                    self.assertEqual(len(block["attention"][0]),heads)
                    for head in block["attention"][0]:
                        self.assertAlmostEqual(sum(head[0]),1,places=4)
                if kind=="reader":
                    self.assertEqual(len(row["cross"][0][0]),len(row["paths"][0]["ids"])+1)
