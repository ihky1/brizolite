from unittest import TestCase
import torch

from experiments import vprism07 as exp
from experiments.prism07_data import TRAIN,HELD,POOL,FRESH,OPS,training_rows,step,scenarios
from experiments.prism07_model import resolve,features,Binder,Dynamics


class BindingTests(TestCase):
    def test_splits(self):
        self.assertFalse(set(POOL)&set(FRESH))
        for kind in TRAIN:
            self.assertFalse(set(TRAIN[kind])&set(HELD[kind]))
        self.assertEqual(list(training_rows(40)),list(training_rows(40)))
        for n in range(2,17):
            left = list(scenarios(n,2,100,False))
            right = list(scenarios(n,2,100,True))
            for a,b in zip(left,right):
                self.assertEqual(a[:3],b[:3])
                for act,row in zip(b[2],b[3]):
                    self.assertEqual(resolve(b[0],row.text,(row.op,row.a,row.b)),act)

    def test_swap_copy_and_conditional(self):
        self.assertEqual(step((2,6),(8,0,1)),(6,2))
        self.assertEqual(step((2,6),(9,0,1)),(2,2))
        self.assertEqual(step((2,6),(10,0,1)),(2,6))
        self.assertEqual(step((2,6),(10,1,0)),(3,5))
        self.assertEqual(step((6,6),(10,0,1)),(6,6))

    def test_intermediate_targets(self):
        original = exp.DEVICE
        try:
            exp.DEVICE = "cpu"
            table = exp.local_table()
            gen = torch.Generator().manual_seed(7)
            for n in range(2,17):
                s,a = exp.paired_batch(n,4,gen)
                y = exp.labels(s,a,table)
                self.assertTrue(torch.equal(s[::2],s[1::2]))
                for state,acts,ys in zip(s.tolist(),a.tolist(),y.tolist()):
                    for act,target in zip(acts,ys):
                        state = step(state,act)
                        self.assertEqual(list(state),target)
        finally:
            exp.DEVICE = original

    def test_invalid_is_failure(self):
        self.assertIsNone(resolve(["a","b"],"move a into unknown",(0,1,3)))
        initial = torch.zeros(1,2,dtype=torch.long)
        target = torch.ones(1,4,2,dtype=torch.long)
        invalid = torch.tensor([[False,True,False,False]])
        out = exp.scores(target,target,initial,invalid)
        self.assertEqual(out[1]["exact"],1)
        self.assertEqual(out[4]["exact"],0)

    def test_linear_without_encoder(self):
        op,ptr = Binder("linear",2)(*features(["Move two to Seoul"],None,{},"cpu"))
        self.assertEqual(op.shape,(1,len(OPS)))
        self.assertTrue((ptr[:,:,4:]<0).all())
        world = Dynamics("ce",torch.zeros(8,256))
        with torch.no_grad():
            self.assertEqual(world(torch.zeros(1,16,dtype=torch.long),
                                   torch.tensor([[[8,1,15]]]),True)[1].shape,(1,1,16,8))
