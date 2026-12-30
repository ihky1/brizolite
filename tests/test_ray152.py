import unittest
from experiments.ray152_format import train_templates,equivalent,compile_claims
from experiments.ray_v152 import torch,gate,route,guard,fit,scorer,np,predict
from pathlib import Path
from tempfile import TemporaryDirectory
import json


class Preservation(unittest.TestCase):
    def test_roundtrip(self):
        matrix = train_templates()
        claims,k = compile_claims('Text','Who left first?',['Lee','Bo'],matrix)
        self.assertEqual(k,1)
        self.assertIn('Lee left first.',claims[0])
        self.assertFalse(equivalent('Who left first?','Lee',1,'Bo left first.'))
        self.assertFalse(equivalent('Is it cold?','No',5,'It is true that it is cold.'))
        self.assertEqual(compile_claims('','Is it not blue?',['Yes','No'],matrix)[1],0)
        self.assertEqual(compile_claims('','Who did they ask?',['Lee','Bo'],matrix)[1],0)

    def test_disagreement(self):
        a = torch.tensor([[2.,-2.]])
        self.assertTrue(guard(a,a))
        self.assertFalse(guard(a,-a))

    def test_gate(self):
        m = gate()
        z = torch.randn(4,4,3)
        mask = torch.ones(4,3,dtype=torch.bool)
        args = mask,mask[:,0],m
        a,p = route(z,*args)
        b,q = route(z.flip(2),*args)
        torch.testing.assert_close(p,q)
        torch.testing.assert_close(a,b.flip(1))

    def test_pipeline(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        info = dict(widths=[2]*30,splits=[12,8,6,4],labels=[0,1]*13,
                    attrs=[[0]*len(train_templates())]*30,rules=[0]*30,
                    direct=list(range(30)),compat=list(range(30,90)),rewrite=list(range(30,90)))
        h,proj = torch.randn(90,1024),torch.randn(8,1024)*.02
        heads = {k:scorer(k) for k in ('direct','compat')}
        with TemporaryDirectory() as work:
            router,temp = fit(info,h,proj,heads,train_templates(),Path(work))
            pred = json.loads((Path(work)/'predictions.json').read_text())
            live = predict(h[[26,82,83,82,83]],proj,heads,2,False,router,temp)
            offline = (torch.tensor(pred['routed'][0][:2])/temp['routed']).softmax(0)
            torch.testing.assert_close(live,offline)

    def test_group_integrity(self):
        from experiments.ray152_pack import group
        self.assertEqual(group('Example','A'),group(' example ','B'))

    def test_fallback(self):
        from experiments.ray15_format import compatibility
        q = 'Is it not blue?'
        prompts,k = compile_claims('d',q,['Yes','No'],train_templates())
        self.assertEqual(k,0)
        self.assertEqual(prompts,[compatibility('d',q,o) for o in ('Yes','No')])
