import unittest
from experiments.ray_v162 import margin,loss,trusted,torch,adapt,merge
from experiments.ray162_data import read,OUT

class Adaptive(unittest.TestCase):
    def test_margin_only_at_risk(self):
        y = torch.tensor([0])
        parent = torch.tensor([[2.,0.]])
        for gap,penalty in [(1.,0.),(.25,.125),(-.5,.5)]:
            z = torch.tensor([[gap,0.]])
            base = torch.nn.functional.cross_entropy(z,y)
            self.assertAlmostEqual(float(loss(z,y,parent,torch.zeros_like(z))-base),penalty,places=5)
            self.assertAlmostEqual(float(loss(z,y,parent.flip(1),torch.zeros_like(z))-base),0.)

    def test_gate_and_filter(self):
        labels = torch.zeros(516,dtype=torch.long)
        teacher = torch.tensor([[1.,0.]]).repeat(516,1)
        parent = teacher.clone()
        teacher[128:256] = torch.tensor([0.,1.])
        teacher[-1] = torch.tensor([0.,1.])
        soft,meta = trusted(teacher,labels,parent,torch.arange(4),4)
        self.assertEqual(meta['permit'],[True,False,True,True])
        self.assertEqual(soft.argmax(1).tolist(),[0]*4)
        self.assertEqual((soft.sum(1)>0).tolist(),[True,False,True,False])

    def test_upper_layers(self):
        from types import SimpleNamespace
        from transformers import Qwen3Config,Qwen3ForCausalLM
        net = Qwen3ForCausalLM(Qwen3Config(hidden_size=32,intermediate_size=64,num_hidden_layers=10,
                 num_attention_heads=2,num_key_value_heads=1,head_dim=16,vocab_size=128)).model
        net.eval().requires_grad_(False)
        view = SimpleNamespace(layers=net.layers[-8:])
        adapt(view)
        self.assertEqual(len([p for p in net.parameters() if p.requires_grad]),32)
        self.assertFalse(any(p.requires_grad for p in net.layers[1].parameters()))
        x = torch.tensor([[1,2,3]])
        h = net(x).last_hidden_state
        h.sum().backward()
        self.assertTrue(all(p.grad is not None for p in net.parameters() if p.requires_grad))
        merge(view)
        torch.testing.assert_close(h,net(x).last_hidden_state)

    def test_inputs(self):
        self.assertEqual(read(OUT/'data.json')['splits'],[16384,2560,5080])
        self.assertEqual(len(read(OUT/'s1mb.json')['sets']),6)

    def test_s1mb_public_references(self):
        spec = read(OUT/'s1mb.json')
        refs = read(OUT/'references.json')['models']
        self.assertEqual(refs['typesafe__jev_1_13']['by_task'],
                         {k:v['published_jev_113'] for k,v in spec['sets'].items()})
        for row in refs.values():
            self.assertEqual(set(row['by_task']),set(spec['sets']))
            self.assertAlmostEqual(row['mean'],sum(row['by_task'].values())/6)

    def test_artifacts(self):
        from experiments.ray_v162 import verify,load_file,MODES,np
        for name,digest in read(OUT/'checksums.json').items():
            verify(OUT/name,digest)
        stats = read(OUT/'training.json')
        preds = read(OUT/'predictions.json')
        for mode in MODES:
            state = load_file(str(OUT/(mode+'.safetensors')))
            self.assertEqual(len(state),32)
            self.assertEqual(sum(p.numel() for p in state.values()),stats['arms'][mode]['training']['trainable'])
            self.assertEqual(stats['arms'][mode]['parameters'],stats['arms']['gold']['parameters'])
            self.assertEqual(np.array(preds[mode]).shape,(5080,6))
            self.assertTrue(np.isfinite(preds[mode]).all())
        m = read(OUT/'metrics.json')
        for k,n in [('fresh',640),('retention',3200)]:
            for a in m[k]['models'].values():
                self.assertEqual(a['n'],n)
                self.assertEqual(a['invalid'],0)
