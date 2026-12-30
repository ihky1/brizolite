import unittest
from experiments.ray141_data import Random,interventions,pairs
from experiments.ray_v141 import grouped,torch,schedule
from experiments.ray141_eval import delta,np
from experiments.ray141_jev import payload


class Transfer(unittest.TestCase):
    def test_interventions(self):
        for g in interventions(Random(17)):
            self.assertEqual(len({tuple(r[2]) for r in g}),1)
            self.assertEqual(g[0][0],g[2][0])
            self.assertEqual(g[1][0],g[3][0])
            self.assertEqual(g[0][1],g[1][1])
            self.assertNotEqual(g[0][-1],g[1][-1])
            self.assertEqual(g[2][-1],g[3][-1])
            self.assertNotIn(g[2][-1],[g[0][-1],g[1][-1]])

    def test_schedule(self):
        groups = [i for k,i in schedule() if k=='groups']
        ids = np.concatenate(groups).reshape(-1,4)
        self.assertTrue((np.diff(ids,axis=1)==1).all())
        self.assertEqual(sorted(ids.flatten()),list(range(1024)))

    def test_loss(self):
        y = torch.tensor([2,0,1,1])
        z = torch.nn.functional.one_hot(y,4).float().requires_grad_()
        a = grouped(z,y)
        self.assertLess(a,grouped(-z,y))
        self.assertTrue(torch.isfinite(torch.autograd.grad(a,z)[0]).all())

    def test_options(self):
        opts = ['apple','banana','orange']
        req = payload('text','question',opts)
        self.assertEqual(list(req['questions']['answer']['criteria'].values()),opts)
        for _,q in pairs('text','question',opts,True):
            self.assertTrue(all(v in q for v in opts))

    def test_paired(self):
        self.assertEqual(delta(np.ones(320),np.ones(320))['ci95'],[0.,0.])
