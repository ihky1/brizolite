import unittest
from experiments.ray_v161 import torch,correction,objective,MODES
from experiments.ray161_data import OUT,read


class Preservation(unittest.TestCase):
    def test_identity(self):
        head = correction(32)
        h = torch.randn(4,32)
        self.assertEqual(head(h).abs().max().item(),0)
        head[-2].bias.data.fill_(5)
        self.assertEqual(head(h).max().item(),2)

    def test_protect(self):
        z = torch.tensor([[2.,1.,-1e4]])
        delta = torch.tensor([[-2.,2.,0.]],requires_grad=True)
        for label in (0,1):
            values = {k:objective(z,delta,torch.tensor([label]),torch.zeros_like(z),k) for k in MODES}
            self.assertEqual(values['gold'],values['distill'])
            self.assertEqual(values['protect'],values['combined'])
            self.assertEqual(bool(values['protect']>values['gold']),label==0)
        soft = torch.tensor([[.8,.2,0.]])
        objective(z,delta,torch.tensor([0]),soft,'combined').backward()
        self.assertTrue(torch.isfinite(delta.grad).all())
        self.assertEqual(delta.grad[0,2].item(),0)

    def test_panels(self):
        self.assertEqual(read(OUT/'data.json')['splits'],[100000,2048,3840])
        cache = read(OUT/'jev.json')
        self.assertEqual(len(cache['choice']),640)
        self.assertEqual(cache['digest'],read(OUT/'external.json')['digest'])
        for key in ('tokenizer.json','tokenizer_config.json'):
            self.assertEqual(read(OUT/'teacher.json')['files'][key],
                read(OUT.parent/'ray-v16/models.json')['4B']['files'][key])

    def test_artifacts(self):
        from experiments.ray_v161 import verify,load_file,np
        for name,digest in read(OUT/'checksums.json').items():
            verify(OUT/name,digest)
        stats = read(OUT/'training.json')
        preds = read(OUT/'predictions.json')
        self.assertEqual(set(preds),set(MODES)|{'nova16'})
        for mode in MODES:
            state = load_file(str(OUT/(mode+'.safetensors')))
            model = correction(len(state['0.weight']))
            model.load_state_dict(state)
            self.assertEqual(sum(p.numel() for p in model.parameters()),stats['trainable'])
            scores = np.asarray(preds[mode])
            self.assertEqual(scores.shape,(3840,6))
            self.assertTrue(np.isfinite(scores).all())
            # Parent and child project batches of 3840 and 5888 respectively.
            # Allow for FP32 reduction order at the scale of the actual logits.
            parent = np.asarray(preds['nova16'])
            tolerance = 8*np.finfo(np.float32).eps*max(1,np.abs(parent).max())
            self.assertLessEqual(np.abs(scores-parent).max(),2+tolerance)

    def test_preservation_counts(self):
        data = read(OUT/'metrics.json')
        for k,n in [('fresh',640),('retention',2560),('focus',240),('other',400)]:
            panel = data[k]
            result = panel['delta']['combined-nova16']
            self.assertEqual(result['wins']+result['both'],panel['models']['combined']['correct'])
            self.assertEqual(result['losses']+result['both'],panel['models']['nova16']['correct'])
            self.assertEqual(panel['models']['combined']['n'],n)
