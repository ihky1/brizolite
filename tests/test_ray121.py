import unittest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from experiments.ray_v121 import parse,aligned,adapt,pool,head


class Alignment(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_strict_parse(self):
        self.assertEqual(parse('Yes.<|im_end|>',False),1)
        self.assertEqual(parse('Yes</think>\n\nNo.',True),0)
        self.assertIsNone(parse('Yes',True))
        self.assertIsNone(parse('Unknown',False))

    def test_objective(self):
        y = torch.tensor([1,0,0,1])
        z = y*6.-3
        self.assertLess(aligned(z,y,True),aligned(-z,y,True))
        self.assertGreater(aligned(z,y,True),aligned(z,y,False))

    def test_padding_and_gradients(self):
        net = Qwen3ForCausalLM(Qwen3Config(vocab_size=80,hidden_size=32,num_hidden_layers=28,
            num_attention_heads=4,num_key_value_heads=2,head_dim=8,intermediate_size=64)).eval().requires_grad_(False).model
        ids = torch.tensor([[2,3,4,0],[7,6,9,10]])
        pos = torch.tensor([2,3])
        for mode in ('last','multi','bidir'):
            z = pool(net,ids,pos,mode)
            self.assertEqual(head(net,mode)(z).shape,(2,1))
            torch.testing.assert_close(z[:1],pool(net,ids[:1,:3],pos[:1],mode),atol=2e-5,rtol=1e-4)
        self.assertFalse(torch.allclose(z,pool(net,ids,pos,'multi')))
        before = pool(net,ids,pos,'last')
        adapt(net)
        after = pool(net,ids,pos,'lora')
        torch.testing.assert_close(before,after)
        head(net,'lora')(after).sum().backward()
        self.assertEqual(sum(p.grad is not None for p in net.parameters()),112)

    def test_missing_is_incorrect(self):
        from experiments.ray121_eval import generated
        rows = [1,0,0,1]*160
        self.assertEqual(generated(rows)['complete']['delta'],1)
        rows[1] = None
        r = generated(rows)
        self.assertEqual(r['unparsed'],1)
        self.assertEqual(r['accuracy'],639/640)
        self.assertEqual(r['complete']['delta'],159/160)
        self.assertIsNone(generated([None]*640)['parsed_accuracy'])

    def test_training_extension(self):
        from experiments.ray121_data import rows,training
        data = rows()
        self.assertEqual(len(data),24576)
        self.assertTrue(set(training()).issubset(data))
        self.assertEqual([v for d,q,v in data[:12288]],[1,0,0,1]*3072)
