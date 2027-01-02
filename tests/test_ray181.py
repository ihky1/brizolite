import unittest
from experiments.ray181_data import training, triples, step, OUT, read, sha256
from experiments.ray181_eval import diagnostics, groups, ci, np
from experiments.ray_v181 import torch, Tracker, objective, events, gather


class WorldTest(unittest.TestCase):
    def test_pairs_and_rollouts(self):
        rows = list(training(96))
        for (r,g,a),(s,h,b) in zip(rows[::2],rows[1::2]):
            self.assertEqual((r[3:],g,a),(s[3:],h,b))
            self.assertNotEqual(r[2],s[2])
            self.assertEqual([step(v,act) for v,act in zip(g,a)],g[1:])

    def test_counterfactual(self):
        cases = list(triples())
        self.assertEqual(len(cases),720)
        for (r,g,a),(s,h,b),(t,j,c) in zip(cases[::3],cases[1::3],cases[2::3]):
            self.assertEqual((r[1],r[3:],g,a),(s[1],s[3:],h,b))
            self.assertNotEqual(r[2],s[2])
            self.assertEqual(g[:-1],j[:-1])
            self.assertEqual(a[:-1],c[:-1])
            self.assertNotEqual(g[-1],j[-1])
            self.assertNotEqual(r[-1],t[-1])
            self.assertEqual(len(a),6)

    def test_no_future_question(self):
        prefix = [248045,846,198,12,17,198,11,91,248046]
        self.assertEqual(events(prefix+[19,198,4]),[4,7])
        h = torch.arange(24).reshape(2,12,1)
        m = torch.tensor([[0]*3+[1]*9,[1]*12])
        v,length = gather(h,m,[[4,7],[2]])
        self.assertEqual(length.tolist(),[2,1])
        self.assertEqual(v[0,:2,0].tolist(),[7,10])
        self.assertEqual(v[1,0,0].item(),14)
        net = Tracker(16)
        lines = torch.randn(2,7,16)
        other = lines.clone()
        other[:,2:] += torch.randn_like(other[:,2:])
        def trace(x):
            return net(x,torch.tensor([7,7]),torch.randn(2,16),torch.randn(2,10))[1]
        torch.testing.assert_close(trace(lines)[:,:2],trace(other)[:,:2])

    def test_ablation(self):
        net = Tracker(16)
        rows = list(training(3))
        y = torch.tensor([r[0][-1] for r in rows])
        g,a = [torch.tensor(v) for v in list(zip(*rows))[1:]]
        inputs = [torch.randn(6,7,16),torch.full((6,),4),torch.randn(6,16),torch.randn(6,10)]
        torch.testing.assert_close(net(*inputs)[0],inputs[-1])
        gradients = []
        for target in (None,torch.randn(6,3,4,256)):
            net.zero_grad(set_to_none=True)
            objective(net,inputs,y,g,a,target).backward()
            self.assertEqual(net.predict.weight.grad is None,target is None)
            gradients.append(net.cell.weight_hh.grad.clone())
        self.assertFalse(torch.allclose(*gradients))

    def test_eval(self):
        gold,acts = [np.array(x) for x in list(zip(*triples()))[1:]]
        result = diagnostics(gold,acts[:,:,1:],gold,acts)
        for k in ('binding','slot_accuracy','all_steps','final','causal_pairs','changed'):
            self.assertEqual(result[k],1.)
        self.assertEqual(result['copy_all'],0)
        v = np.zeros(3560)
        v[-240:] = 1
        self.assertAlmostEqual(ci(groups(v))['mean'],1/3)

    def test_manifest(self):
        d = read(OUT/'data.json')
        self.assertEqual(d['splits'],[8192,2048,512,3560])
        teacher = OUT.parent/'prism-v0.11/jepa.safetensors'
        self.assertEqual(sha256(teacher.read_bytes()).hexdigest(),d['prism'])

    def test_artifacts(self):
        from experiments.ray181_predict import tracker
        for name,digest in read(OUT/'checksums.json').items():
            self.assertEqual(sha256((OUT/name).read_bytes()).hexdigest(),digest)
        for key in ('base','know'):
            for mode in ('plain','prism'):
                for seed in (17,29,43):
                    net = tracker(key,mode,seed)
                    self.assertFalse(hasattr(net,'predict'))
                    self.assertEqual(sum(p.numel() for p in net.parameters()),1448154)
                    self.assertTrue(all(torch.isfinite(p).all() for p in net.parameters()))
                    scores = net(torch.zeros(1,7,2560),torch.tensor([7]),torch.zeros(1,2560),torch.zeros(1,10))[0]
                    self.assertTrue(torch.isfinite(scores).all())

    def test_metrics(self):
        stats = read(OUT/'metrics.json')
        for key in ('base','know'):
            row = stats[key]
            self.assertEqual(len(row['runs']),7)
            diff = row['means']['prism']['macro']-row['means']['plain']['macro']
            self.assertAlmostEqual(diff,row['contrasts']['prism-plain']['macro']['mean'])

    def test_oracle(self):
        from experiments.ray181_oracle import stats
        d = read(OUT/'oracle.json')
        gold = np.array([s for i,(_,s,_) in enumerate(triples()) if i%3!=1])
        self.assertEqual(len(gold),d['stories'])
        self.assertEqual(stats(gold[:,1:],gold),d['gold'])
        self.assertEqual(stats(np.repeat(gold[:,:1],6,axis=1),gold),d['copy'])
        for key in ('base','know'):
            for mode in ('plain','prism'):
                runs = d[key][mode]['runs']
                self.assertEqual(len(runs),3)
                for run in runs:
                    for part in ('predicted_initial','predicted_roles','predicted_both'):
                        self.assertLessEqual(run[part]['all_steps'],run[part]['final'])
