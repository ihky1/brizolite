import unittest
from itertools import permutations
import torch
from experiments.ray124_data import canonical, rules, STATES, trajectories, prompts, ACTIONS
from experiments.ray_v124 import Adaptive, Simulator, rollout


class AdaptiveWorlds(unittest.TestCase):
    def test_isolation(self):
        tables = [t for t,_ in rules()]
        self.assertEqual(len(set(map(canonical,tables))),83)
        for t in tables:
            for mask in ACTIONS:
                self.assertTrue(any(t[i]!=t[i^mask] for i in range(16)))
        t = tables[0]
        for perm in permutations(range(4)):
            x = tuple(t[STATES.index(tuple(v[i] for i in perm))] for v in STATES)
            self.assertEqual(canonical(t),canonical(x))

    def test_sequences(self):
        self.assertEqual(len(set(prompts())),640)
        for i,(docs,raw,actions,labels) in enumerate(trajectories(True)):
            x = i%16
            table = rules()[-8+i//16][0]
            self.assertEqual(table[x],labels[0])
            for j,a in enumerate(actions):
                x ^= ACTIONS[a]
                self.assertEqual(table[x],labels[j+1])
                self.assertTrue(raw[j][0].startswith(docs[0][0]))
                self.assertIn('Add ' if STATES[x][a] else 'Remove ',raw[j][0].split('.')[-2])
                self.assertNotEqual(docs[j],docs[j+1])

    def test_gating(self):
        h = torch.randn(4,1024)
        gate = torch.nn.Linear(1024,1)
        clf = torch.nn.Linear(1024,1)
        sim = Simulator()
        model = Adaptive(clf,sim,gate,'adaptive').eval()
        with torch.no_grad():
            gate.weight.zero_()
            gate.bias.fill_(-2)
            self.assertTrue(torch.equal(model(h),clf(h)))
            gate.bias.fill_(2)
            self.assertTrue(torch.allclose(model(h),clf(h)+sim(h)[1]))

    def test_rollout(self):
        x = torch.randn(3,1024)
        s = Simulator()
        a = torch.arange(15).view(3,5)%4
        y = rollout(s,x,a)
        self.assertEqual(tuple(y.shape),(3,5,1024))
        self.assertTrue(torch.allclose(y[:,0],s(x)[0][torch.arange(3),a[:,0]]))
        y[:,-1].sum().backward()
        self.assertTrue(torch.isfinite(s.decode.weight.grad).all())

    def test_text_updates(self):
        from experiments.ray124_updates import apply_updates
        for states,raw,_,_ in trajectories(True):
            self.assertEqual([(apply_updates(d),q) for d,q in raw],states[1:])
        for cmd in ('Add unknown.', 'Erase visa.', 'Add visa. Skip.'):
            with self.assertRaises(ValueError):
                apply_updates('visa: absent. Updates in order: '+cmd)
