import unittest
from experiments.ray14_data import candidates, policies, novel, Random, np
from experiments.ray14_eval import score
from experiments.ray_v14 import objective, torch, schedule


class DecisionTest(unittest.TestCase):
    def test_loss(self):
        z = torch.tensor([[2.,3.,1.]],requires_grad=True)
        for relative in (False,True):
            a = objective(z,torch.tensor([1]),relative)
            b = objective(z[:,[1,2,0]],torch.tensor([0]),relative)
            self.assertTrue(torch.allclose(a,b))
            self.assertTrue(torch.isfinite(torch.autograd.grad(a,z)[0]).all())
        self.assertEqual(objective(z[:,:1],torch.tensor([1]),True),
                         objective(z[:,:1],torch.tensor([1]),False))

    def test_format(self):
        with self.assertRaises(ValueError):
            candidates('','pick',['A',' a'])
        opts = ['first','second','third']
        self.assertEqual(candidates('d','q',opts),candidates('d','q',opts[::-1])[::-1])

    def test_families(self):
        rules = list(policies(Random(14)))
        self.assertEqual(len(set(q for _,q,_,_ in rules)),192)
        for task,(d,q,opts,y) in novel(Random(14)):
            if task=='two_hops':
                edges = [e.split(' to ') for e in d.split(': ')[1].split(', ')]
                reached = {q[-2]}
                for _ in range(2):
                    reached = {v for u,v in edges if u in reached}
                self.assertEqual(reached,{opts[y]})
            else:
                circle = d.split(': ')[1].split(', ')
                self.assertEqual(opts[y],circle[(circle.index(q[9])+int(q.split()[4]))%5])

    def test_schedule(self):
        data = {str(k):(np.ones((k*47,8)),[0]*47) for k in range(1,8)}
        batches = schedule(data)
        for key in data:
            self.assertEqual(sorted(i for k,idx,n in batches if k==key for i in idx),list(range(47)))

    def test_macro(self):
        r = score(np.array([1.,0.,1.,0.,1.,0.,0.]),[('x',2,0),('x',2,0),('y',3,2)])
        self.assertEqual(r['macro']['accuracy'],.5)
