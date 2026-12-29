import unittest
from experiments.ray_v98 import verify,evaluate
from experiments.ray98_data import commands
from experiments.prism07_data import TRAIN,WORD,FRESH


class Transfer(unittest.TestCase):
    def test_partition(self):
        rows = verify('a silver cup | 1,3 | 2,4')
        self.assertEqual([evaluate(p) for _,p in rows],[5,5,10,10])
        self.assertTrue(all(len(p)==11 for _,p in rows))

    def test_bad_explanation(self):
        for text in ['a prize | 1,3 | 2,3','a prize | 1,3 | 2','never win | 1,3 | 2,4']:
            self.assertFalse(verify(text))

    def test_commands(self):
        before = TRAIN.copy()
        rows = commands()
        self.assertEqual(before,TRAIN)
        self.assertEqual(len(rows),8192)
        for r in rows:
            words = WORD.findall(r['text'])
            self.assertFalse(set(FRESH).intersection(words))
            self.assertLess(max(r['a'],r['b']),len(words))
