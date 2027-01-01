import unittest
from experiments.ray18_eval import families,paired,np
from experiments.ray18_data import scenarios, Random, records, read, OUT
from experiments.ray18_predict import restore
from experiments.ray_v18 import install, torch, nn, decide, Decision, chunks


def tiny():
    lm = nn.Module()
    lm.lm_head = nn.Linear(12,40)
    lm.model = nn.Module()
    lm.model.language_model = nn.Module()
    layers = nn.ModuleList()
    for i in range(32):
        layer = nn.Module()
        if i%4==3:
            layer.self_attn = nn.Module()
            for key in ('q_proj','v_proj'):
                setattr(layer.self_attn,key,nn.Linear(12,12))
        layers.append(layer)
    lm.model.language_model.layers = layers
    return lm


class NativeTest(unittest.TestCase):
    def test_scenarios(self):
        rows = list(scenarios())
        self.assertEqual(len({(r[1],r[2]) for r in rows}),720)
        for a,b,c in zip(rows[::3],rows[1::3],rows[2::3]):
            self.assertEqual(a[1],b[1])
            self.assertEqual(a[3:],b[3:])
            self.assertNotEqual(a[2],b[2])
            self.assertNotEqual(a[1],c[1])
            self.assertEqual(a[2:4],c[2:4])
            self.assertNotEqual(a[4],c[4])

    def test_records(self):
        rng = Random(18)
        for _ in range(20):
            rules,lines,labels = records(rng)
            self.assertEqual(len(set(lines)),20)
            threshold = int(rules.split('. Rank')[0].split()[-1])
            for line,(lane,eligible,rank) in zip(lines,labels,strict=True):
                name,x = line[:-1].split()
                self.assertIn(name+'='+chr(65+lane),rules)
                self.assertEqual(rank,int(x)%5)
                self.assertEqual(eligible==0,int(x)>=threshold if 'at least' in rules else int(x)<=threshold)

    def test_lora_depth_and_restore(self):
        model = tiny()
        params = install(model)
        self.assertEqual(len(params),32)
        h = torch.randn(3,12)
        for layer in model.model.language_model.layers:
            if hasattr(layer,'self_attn'):
                h = layer.self_attn.q_proj(h)+layer.self_attn.v_proj(h)
        head = Decision(12)
        weight = model.lm_head.weight[:10]
        z = decide(h,weight,head,torch.arange(3))
        torch.testing.assert_close(z,h@weight.T)
        z.sum().backward()
        for key,p in params.items():
            self.assertIsNotNone(p.grad)
            if '.b.' in key:
                self.assertGreater(float(p.grad.abs().sum()),0)
        state = {**params,**{'head.'+k:v for k,v in head.state_dict().items()}}
        restored = tiny()
        restore(restored,state)
        self.assertFalse(any(p.requires_grad for p in restored.parameters()))
        with self.assertRaises(ValueError):
            restore(tiny(),{})

    def test_balanced_macro(self):
        a,b = np.zeros(2600),np.zeros(2600)
        a[2360:] = 1
        self.assertEqual([len(x) for x in families(a)],[60]*4+[120]*2)
        self.assertAlmostEqual(paired(a,b)['mean'],1/3)
        a[1640:2360] = 1
        self.assertEqual(paired(a,b)['ci95'],[1.,1.])

    def test_token_buckets(self):
        ids = [[0]*i for i in (27,1,6,6,4,50,12,16,6)]
        buckets = list(chunks(ids,48,3))
        self.assertEqual(sorted(np.concatenate(buckets)),list(range(len(ids))))
        for idx in buckets:
            self.assertTrue(len(idx)==1 or max(len(ids[i]) for i in idx)*len(idx)<=48)

    def test_split(self):
        manifest = read(OUT/'data.json')
        self.assertEqual(manifest['splits'],[16384,512,2600])
        self.assertEqual(np.prod(manifest['dense'])+manifest['splits'][0],262144)

    def test_returned_weights(self):
        from experiments.ray_v18 import load_file,verify
        for filename,digest in read(OUT/'checksums.json').items():
            verify(OUT/filename,digest)
        for arm in ('base','know'):
            weights = load_file(str(OUT/(arm+'.safetensors')))
            stats = read(OUT/(arm+'-training.json'))
            self.assertEqual(sum(v.numel() for v in weights.values()),stats['trainable'])
            self.assertEqual(len([k for k in weights if k.endswith('.b.weight')]),16)
            self.assertTrue(all(v.isfinite().all() and v.abs().sum()>0 for v in weights.values()))
            self.assertEqual(stats['decisions'],262144)
            self.assertEqual(len(stats['loss']),stats['steps'])

    def test_results(self):
        data = read(OUT/'metrics.json')
        self.assertEqual(len(data['measured']),8)
        for metrics in data['measured'].values():
            self.assertAlmostEqual(metrics['macro'],np.mean(list(metrics['families'].values())))
            self.assertEqual(metrics['unhandled'],0)
