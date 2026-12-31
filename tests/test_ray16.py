import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from transformers import Qwen3Config,Qwen3ForCausalLM
from experiments.ray_v16 import torch,adapt,merge,restore,last,save_file,verify,np
from experiments.ray16_eval import contrast,OUT,read


class ScalingStudy(unittest.TestCase):
    def test_roundtrip(self):
        for size in (32,64):
            config = Qwen3Config(hidden_size=size,intermediate_size=128,num_hidden_layers=1,
                     num_attention_heads=2,num_key_value_heads=1,head_dim=32,vocab_size=128)
            net = Qwen3ForCausalLM(config).model.eval().requires_grad_(False)
            from copy import deepcopy
            restored = deepcopy(net)
            adapt(net)
            params = {k:p.detach() for k,p in net.named_parameters() if p.requires_grad}
            self.assertEqual(len(params),4)
            for k,v in params.items():
                if 'up.weight' in k:
                    v.normal_(std=.03)
            x = torch.tensor([[2,3,4,5],[5,4,4,4]])
            end = torch.tensor([3,1])
            expected = last(net,x,end)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'model.safetensors'
                save_file(params,str(path))
                restore(restored,path)
            merge(net)
            for model in [net,restored]:
                torch.testing.assert_close(last(model,x,end),expected,atol=1e-5,rtol=1e-4)
                torch.testing.assert_close(last(model,x[1:,:2],end[1:])[0],expected[1],atol=1e-5,rtol=1e-4)

    def test_pairing(self):
        rows = [('task','','',['A','B'],y) for y in [0,0,1,1,1,1,1,1]*10]
        z = np.eye(2)[[r[-1] for r in rows]]
        stats = contrast(rows,z)
        self.assertEqual(stats['all_four'],20)
        self.assertEqual(stats['changed_correct'],20)
        self.assertEqual(contrast(rows,np.ones_like(z))['changed_correct'],0)

    def test_same_tokenizer(self):
        specs = read(OUT/'models.json')
        for k in ['tokenizer.json','tokenizer_config.json']:
            self.assertEqual(len({s['files'][k] for s in specs.values()}),1)
        self.assertEqual(read(OUT/'data.json')['splits'],[8192,1024,3200])

    def test_artifacts(self):
        from safetensors import safe_open
        stats = read(OUT/'training.json')['arms']
        sizes = ['0.6B','1.7B','4B']
        self.assertEqual(len(stats),7)
        self.assertEqual(len({stats['ray'+s]['training']['steps'] for s in sizes}),1)
        for k,h in read(OUT/'checksums.json').items():
            verify(OUT/k,h)
        for size in sizes:
            model = 'ray'+size
            self.assertEqual(stats[model]['parameters'],stats['base'+size]['parameters'])
            with safe_open(str(OUT/(model+'.safetensors')),framework='pt') as f:
                self.assertTrue(all('self_attn' in k and ('up.weight' in k or 'down.weight' in k) for k in f.keys()))
                self.assertEqual(sum(f.get_tensor(k).numel() for k in f.keys()),stats[model]['training']['trainable'])
        for key,a in stats.items():
            self.assertEqual(len(a['b1']['samples_ms']),64)
            self.assertEqual(len(a['b8']['samples_ms']),16)
            logits = np.asarray(read(OUT/(key+'.json')))
            self.assertEqual(logits.shape,(3200,6))
            self.assertTrue(np.isfinite(logits).all())
