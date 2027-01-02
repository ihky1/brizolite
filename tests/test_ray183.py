import unittest
from experiments.ray183_predict import cascade, np, torch, verify, Ground, load_file
from experiments.ray183_data import SEEDS, OUT, json, groups, fresh, POOL, step
from experiments.ray182_data import words, eligible
from experiments.ray_v183 import contrast


class SemanticTest(unittest.TestCase):
    def test_quartets(self):
        for stage in groups():
            self.assertEqual(len(stage),1024)
            for group in stage:
                pairs = [(words(t)[a],words(t)[b]) for t,_,_,a,b in group]
                self.assertEqual(pairs,[pairs[0],pairs[0],pairs[0][::-1],pairs[0][::-1]])

    def test_blind(self):
        data = list(fresh())
        self.assertEqual(len(data),720)
        for group in zip(*(data[i::4] for i in range(4))):
            a,b,c,d = group
            self.assertEqual(a[1:],b[1:])
            self.assertEqual(c[1:],d[1:])
            self.assertNotEqual(a[0][-1],c[0][-1])
            for row,(start,end),(act,) in group:
                self.assertTrue(eligible(row))
                self.assertEqual(step(start,act),end)
                names = [w for w in words(row[1].splitlines()[0]) if w[0].isupper()]
                self.assertFalse(set(names)&set(POOL))
                self.assertEqual(int(row[3][row[4]]),sum(end[names.index(w)] for w in words(row[2]) if w in names))

    def test_margin(self):
        ptr = torch.tensor([[0,1]]*4)
        roles = torch.eye(2).repeat(4,1,1)*5
        self.assertEqual(contrast(5,(None,None,roles),ptr),0)
        self.assertGreater(contrast(6,(None,None,-roles),ptr),0)
        self.assertEqual(contrast(7,(None,None,-roles),ptr),0)

    def test_cascade(self):
        def small(lines):
            return [np.array([[20.,0],[0.,0]]),np.zeros((2,2,3)),np.zeros((2,2,2))]
        def expert(lines):
            self.assertEqual(lines,['second'])
            return [np.ones_like(a[:1]) for a in small(lines)]
        result,mask = cascade(small,expert,['first','second'])
        self.assertEqual(mask.tolist(),[False,True])
        self.assertEqual(result[0].tolist(),[[20,0],[1,1]])

    def test_replay(self):
        for name,h in json.loads((OUT/'checksums.json').read_text()).items():
            verify(OUT/name,h)
        metrics = json.loads((OUT/'metrics.json').read_text())['metrics']
        self.assertEqual(len(metrics),10)
        for key in ('ettin','base','know'):
            for seed in SEEDS:
                net = Ground(256 if key=='ettin' else 2560)
                net.load_state_dict(load_file(str(OUT/f'{key}-{seed}.safetensors')))
        for result in metrics.values():
            self.assertEqual(len(result['runs']),3)
            for task in result['mean'].values():
                self.assertTrue(0<=task['accuracy']<=1)
                self.assertEqual(task['simulator_mismatch'],0)
