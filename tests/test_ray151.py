import unittest
from experiments.ray151_data import probe,synthetic,NAMES
from experiments.ray151_format import claim,hypothesis


class Hypotheses(unittest.TestCase):
    def test_substitution(self):
        for q in ['Who carried the bag?', 'Which person carried the bag?']:
            self.assertEqual(claim('text',q,'Alex'),('text','Alex carried the bag.'))
        self.assertIn('Alex did not',hypothesis('text','Who did not attend?','Alex'))
        self.assertNotEqual(claim('d','Is it cold?','No'),claim('d','Is it cold?','Yes'))

    def test_roles(self):
        rows = list(synthetic(1024))
        for i,(_,d,q,o,y) in enumerate(rows):
            self.assertEqual(d.index(o[y])<d.index(o[1-y]),(i//16)%2==0)
            self.assertNotIn(o[1-y],claim(d,q,o[y])[1])
            self.assertTrue(all(name not in NAMES for name in o))
        self.assertEqual(len(set(d+q for _,d,q,_,_ in rows)),len(rows))

    def test_pairs(self):
        rows = list(probe())
        self.assertEqual(len(rows),320)
        for i in range(0,320,4):
            a,b,c,d = rows[i:i+4]
            self.assertEqual(a[1],b[1])
            self.assertNotEqual(a[1],c[1])
            self.assertNotEqual(a[2],b[2])
            self.assertEqual(a[2:],(c[2],c[3],1-c[4]))
            self.assertEqual(b[4],a[4])
            self.assertEqual(d[4],c[4])

    def test_matched_scoring(self):
        from experiments.ray151_eval import paired_probe
        rows = list(probe())
        perfect = paired_probe(rows,[[1-y,y] for *_,y in rows])
        self.assertEqual(perfect['both_directions'],160)
        self.assertEqual(perfect['all_four'],80)
        constant = paired_probe(rows,[[1,0]]*320)
        self.assertEqual(constant['correct'],160)
        self.assertEqual(constant['both_directions'],0)

    def test_compiler_no_key(self):
        from experiments.ray151_predict import Hypothesis
        import torch
        model = Hypothesis.__new__(Hypothesis)
        model.stats = {'compat':{'final_T':1}}
        model._scores = lambda prompts,mode: torch.tensor([1. if 'Ava' in p else -1. for p in prompts])
        self.assertEqual(model.choose('d','Who left?',['Ava','Ian']),
                         model.choose('d','Who left?',['Ian','Ava'])[::-1])
        self.assertEqual(model.verify('d','Who left?','Ava'),1)
        with self.assertRaises(ValueError):
            model.choose('d','Who left?',['Ava','Ava'])

    def test_audit(self):
        from experiments.ray151_audit import audit
        from experiments.ray151_data import OUT
        seed = [[d,q,o[y],o[1-y]] for _,d,q,o,y in synthetic(1024)]
        pairs,counts = audit(seed,(OUT/'teacher.json').read_bytes())
        self.assertEqual(len(pairs),865)
        self.assertEqual(counts,{'+':226,'-':639,'?':127})
        with self.assertRaises(ValueError):
            audit(seed,b'{}')
