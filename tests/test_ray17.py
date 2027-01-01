import unittest
from experiments.ray_v17 import torch,Decision,loss,features
from experiments.ray17_data import OUT,read,TYPES


class DecisionTest(unittest.TestCase):
    def test_mask_and_gradient(self):
        head = Decision(16)
        h = torch.randn(3,16)
        prior = torch.randn(3,10)
        kind = torch.arange(3)
        w = torch.tensor([4,2,6])
        z = head(h,prior,kind)
        torch.testing.assert_close(z,prior)
        z.retain_grad()
        y = torch.tensor([0,1,5])
        loss(z,y,w,kind,torch.nn.functional.one_hot(y,10).float()).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(z.grad[:,6:].abs().max(),0)
        self.assertTrue((head.out.weight.grad.view(3,-1).abs().sum(1)>0).all())

    def test_capture(self):
        from transformers import Qwen3Config,Qwen3ForCausalLM
        lm = Qwen3ForCausalLM(Qwen3Config(hidden_size=32,intermediate_size=64,num_hidden_layers=2,
               num_attention_heads=2,num_key_value_heads=1,head_dim=16,vocab_size=128)).eval()
        x = torch.tensor([[2,3,4]])
        h,z = features(lm,x,torch.ones_like(x),list(range(10)))
        torch.testing.assert_close(lm.lm_head(h)[:,:10],z)
        self.assertFalse(lm.lm_head._forward_pre_hooks)

    def test_split(self):
        m = read(OUT/'data.json')
        self.assertEqual(m['splits'],[6144,512,1640])
        self.assertEqual(len(m['sets']),10)

    def test_decisions(self):
        from experiments.ray17_predict import response
        p = torch.tensor([.1,.2,.7])
        self.assertAlmostEqual(response('score',p)['score'],.8)
        self.assertEqual(response('choice',p)['index'],2)
        self.assertAlmostEqual(response('noul',torch.tensor([.75,.25]))['yes'],.75)

    def test_reference(self):
        from experiments.ray17_eval import error,np
        self.assertAlmostEqual(error('noul',np.array([.8,.2]),0),.04)
        self.assertAlmostEqual(error('score',np.array([.25,.25,.5]),1),.125)

    def test_weights(self):
        from experiments.ray_v17 import verify,np
        from safetensors.torch import load_file
        for name,h in read(OUT/'checksums.json').items():
            verify(OUT/name,h)
        for k in ['gold','distilled']:
            state = load_file(str(OUT/(k+'.safetensors')))
            model = Decision(len(state['shared.0.weight']))
            model.load_state_dict(state)
            self.assertEqual(sum(p.numel() for p in model.parameters()),read(OUT/'training.json')['trainable'])
        preds = read(OUT/'predictions.json')
        self.assertEqual(len(preds),7)
        for v in preds.values():
            self.assertEqual(np.array(v).shape,(1640,10))
            self.assertTrue(np.isfinite(v).all())

    def test_paired_scorecard(self):
        score = read(OUT/'metrics.json')
        models = score['measured']
        for k,r in models.items():
            self.assertAlmostEqual(r['choice'],sum(list(r['by_task'].values())[:6])/6)
            if k!='nova162':
                self.assertAlmostEqual(r['noul'],sum(list(r['by_task'].values())[6:8])/2)
                self.assertAlmostEqual(r['score'],sum(list(r['by_task'].values())[8:])/2)
        for key,d in score['contrasts'].items():
            a,b = key.split('-')
            for metric,summary in d.items():
                self.assertAlmostEqual(summary['mean'],models[a][metric]-models[b][metric])
            self.assertAlmostEqual((d['choice']['higher']-d['choice']['lower'])/600,d['choice']['mean'])
        self.assertIn('typesafe__jev_1_13',score['published'])
        self.assertNotIn('score',models['nova162'])
