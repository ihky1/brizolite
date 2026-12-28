from random import Random
from unittest import TestCase
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.ray8_data import SIZES, TASKS, encode, verification
from experiments.ray8_demo import decisions, choose
from experiments.ray8_eval import binary, intervals, ndcg, retrieval
from experiments.v8 import batches


class RayEightTests(TestCase):
    def test_budget_and_buckets(self):
        self.assertEqual(sum(SIZES.values()),3000000)
        self.assertEqual(len(TASKS),4)
        lengths = np.tile(np.arange(1,113),20)
        blocks = batches(lengths,17)
        self.assertEqual(sorted(np.concatenate([x for _,x in blocks])),list(range(len(lengths))))
        for width,idx in blocks:
            self.assertLessEqual(max(lengths[idx]),width)

    def test_input_boundaries(self):
        class Tokenizer:
            cls_token_id,sep_token_id,pad_token_id = 1,2,3
            def __call__(self,texts,max_length,**kw):
                return {"input_ids":[[int(s)]*max_length for s in texts]}
        x = encode(Tokenizer(),["4"],["5"])
        self.assertEqual(x.tolist(),[[1]+[5]*37+[2]+[4]*72+[2]])

    def test_rerank_content_and_order(self):
        with TemporaryDirectory() as tmp:
            archive = Path(tmp)/"s.zip"
            with ZipFile(archive,"w") as z:
                z.writestr("scifact/corpus.jsonl",json.dumps(dict(_id="ID17",title="Topic",text="actual document")))
                z.writestr("scifact/queries.jsonl",json.dumps(dict(_id="q",text="Topic")))
                z.writestr("scifact/qrels/test.tsv","header\nq ID17 1\n")
            rows,matches,n = next(retrieval(archive))
            self.assertEqual(rows[0][0],"Topic actual document")
            self.assertEqual(ndcg(matches,n),1.)
            self.assertLess(ndcg([False,True],1),1.)

    def test_pair_and_calibration(self):
        y = np.array([True,False])
        m = binary(np.array([.9,.1]),y)
        self.assertAlmostEqual(m["brier"],.01)
        self.assertAlmostEqual(m["ece"],.1)
        self.assertEqual(intervals([[1,0]],[[0,0]],True),[.5]*3)
        stream = verification(Random(11))
        for _ in range(10):
            a,b = next(stream),next(stream)
            self.assertEqual(a[0],b[0])
            self.assertNotEqual(a[1],b[1])
            self.assertEqual((a[-1],b[-1]),(1,0))

    def test_prism_disagreement(self):
        from experiments.prism09_demo import Path as Hypothesis
        class Student:
            def score(self,docs,questions,task):
                return [1.]*len(docs)
        class Prism:
            def batch(self,*args):
                return [([Hypothesis(["r"]*7)],0,False,None)]
        result = next(decisions(Student(),Prism(),[["r"]+[""]*6],["remove one"]))
        self.assertIsNotNone(result["ray"])
        self.assertIsNone(result["verified"])
        with self.assertRaises(ValueError):
            choose(Student(),"a","b",["x","x"])
