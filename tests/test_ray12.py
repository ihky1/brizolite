import os
import unittest
from types import SimpleNamespace
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from experiments.ray_v12 import split,Decision,ARMS,inputs
from experiments.ray12_data import BASE


class NovaTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.lm = Qwen3ForCausalLM(Qwen3Config(vocab_size=80,hidden_size=32,num_hidden_layers=4,
            num_attention_heads=4,num_key_value_heads=2,head_dim=8,intermediate_size=64)).eval()
        self.tok = SimpleNamespace(encode=lambda x,**kw:[4 if x=='Yes' else 6])

    def test_native(self):
        ids,last = inputs([[1,5,7],[1,8]],'cpu')
        logits = self.lm(ids,use_cache=False).logits[torch.arange(2),last]
        p,t,w = split(self.lm,self.tok)
        x = p(ids,use_cache=False).last_hidden_state
        for arm in ARMS:
            net = Decision(t,w,arm)
            torch.testing.assert_close(net(x,last),logits[:,4]-logits[:,6],atol=1e-5,rtol=1e-5)
            if arm!='base':
                net(x,last).sum().backward()
                self.assertTrue(all(v.grad is None for v in p.parameters()))
                self.assertTrue(all(v.grad is not None for v in net.parameters() if v.requires_grad))

    def test_tied(self):
        p,t,w = split(self.lm,self.tok)
        self.assertEqual(len(t.layers),2)
        self.assertFalse(any(v.requires_grad for v in Decision(t,w,'base').parameters()))
        self.assertEqual(sum(v.numel() for v in Decision(t,w,'frozen').parameters() if v.requires_grad),33)

    def test_scoring(self):
        import numpy as np
        from experiments.ray12_eval import groups,panels
        z = dict(rte=np.array([1.,-1.]),boolq=np.array([-2.,2.]),copa=np.array([0.,1.]),
                 scifact=np.array([1.,2.]),alchemy=np.array([2.,1.,0.]))
        y = dict(rte=[True,False],boolq=[False,True],copa=[1],
                 scifact=([[0,1]],[1]),alchemy=[[1,0],[1]])
        self.assertAlmostEqual(panels(z,y)['macro'],1.)
        with self.assertRaises(AssertionError):
            groups(np.zeros(4),[[1,2]])

    def test_split_integrity(self):
        from experiments.ray12_data import training
        from experiments.ray11_holdout import held
        train = training()
        self.assertEqual(len(train),12288)
        self.assertTrue({(d,q) for d,q,y in train}.isdisjoint(p for _,g in held() for p in g))
