import unittest
from experiments.ray_v171 import torch, nn, route, flash_order, install
from experiments.ray171_data import OUT, read, transfer
from experiments.ray171_eval import summary, np, prob
from experiments.ray171_predict import restore


def tiny():
    lm = nn.Module()
    lm.model = nn.Module()
    lm.model.language_model = nn.Module()
    last = nn.Module()
    lm.model.language_model.layers = nn.ModuleList([last])
    last.self_attn = nn.Module()
    last.mlp = nn.Module()
    for block, keys in [(last.self_attn,'q_proj v_proj o_proj'),(last.mlp,'gate_proj up_proj down_proj')]:
        for key in keys.split():
            setattr(block,key,nn.Linear(8,8))
    return lm.requires_grad_(False)


class TransferTest(unittest.TestCase):
    def test_interventions(self):
        rows = transfer()
        self.assertEqual(len(rows),1440)
        self.assertEqual(len({(r[1],r[2]) for r in rows}),1440)
        for a,b,c in zip(rows[::3],rows[1::3],rows[2::3]):
            self.assertEqual((a[1],a[3:]),(b[1],b[3:]))
            self.assertNotEqual(a[2],b[2])
            self.assertNotEqual(a[1],c[1])
            self.assertEqual(a[2:4],c[2:4])
            self.assertNotEqual(a[-1],c[-1])

    def test_lora(self):
        lm = tiny()
        x = torch.randn(4,8)
        block = lm.model.language_model.layers[0]
        before = block.self_attn.q_proj(x)
        params = install(lm)
        self.assertEqual(len(params),12)
        y = block.self_attn.q_proj(x)
        torch.testing.assert_close(y,before)
        y.sum().backward()
        self.assertGreater(block.self_attn.q_proj.b.weight.grad.abs().sum(),0)
        self.assertIsNone(block.self_attn.q_proj.base.weight.grad)
        new = restore(tiny(),params)
        self.assertFalse(any(p.requires_grad for p in new.parameters()))
        with self.assertRaises(ValueError):
            restore(tiny(),{})

    def test_teacher_and_route(self):
        z = torch.tensor([[10.,0.],[10.,0.],[0.,0.],[10.,0.]])
        k = torch.tensor([0,1,1,2])
        self.assertEqual(flash_order(z,k).argmax(1).tolist(),[0,1,0,0])
        self.assertEqual(route(z,k,torch.ones(3)).tolist(),[False,False,True,True])

    def test_pair_metrics(self):
        m = summary(np.array([1.,1.,0.]),np.array([2,2,2]))
        self.assertEqual(m['all_three'],0)
        self.assertEqual(m['rephrase_flip'],0)
        self.assertEqual(m['both_facts'],0)
        self.assertEqual(m['both_phrasings'],1)
        p = prob(np.zeros((1,10)),transfer()[:1],[1]*3)
        self.assertEqual(p.max(),.25)
        self.assertEqual(p[0,4:].sum(),0)

    def test_public(self):
        a = read(OUT/'public.json')
        self.assertEqual(a['matched'],137)
        for t,g in a['groups']['all'].items():
            parts = [a['groups'][key][t]['tasks'] for key in ('declared','undeclared')]
            self.assertFalse(set(parts[0])&set(parts[1]))
            self.assertEqual(g['tasks'],parts[0]|parts[1])

    def test_manifest(self):
        self.assertEqual(read(OUT/'data.json')['splits'],[16384,512,3080])
        self.assertEqual(read(OUT/'models.json')['base']['repo'],'Qwen/Qwen3.5-4B')
        self.assertEqual(len(read(OUT/'models.json')),3)

    def test_artifacts(self):
        from experiments.ray_v171 import load_file,verify
        for name,digest in read(OUT/'checksums.json').items():
            verify(OUT/name,digest)
        params = load_file(str(OUT/'adapter.safetensors'))
        self.assertEqual(len(params),12)
        self.assertEqual(sum(v.numel() for v in params.values()),read(OUT/'training.json')['trainable'])
        self.assertTrue(all(torch.isfinite(v).all() and v.abs().sum()>0 for v in params.values()))

    def test_route_replay(self):
        stats = read(OUT/'training.json')
        preds = read(OUT/'predictions.json')
        kinds = torch.tensor([0]*600+[1]*200+[2]*200+[0]*2080)
        again = route(torch.tensor(preds['once']),kinds,torch.tensor(stats['gate']))
        self.assertEqual(again.tolist(),stats['reread'])
        self.assertTrue(np.array_equal(preds['adaptive'],np.where(again.numpy()[:,None],preds['twice'],preds['once'])))
