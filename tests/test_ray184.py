import unittest
from experiments.ray184_data import (traces, fixtures, unseen, transition, words, SEEDS, OUT, json, step)
from experiments.ray_v184 import transition_loss, torch, np, Ground, features, fit, load_file
from experiments.ray184_predict import gate, verify, eligible


class RobustTest(unittest.TestCase):
    def test_transitions(self):
        for story in traces(0,100):
            w = words(story[0][0])
            state = tuple(map(int,w[2::2]))
            for line in story[1:-1]:
                state,choices = transition(line,w[1::2],state)
                self.assertIn([line[1],line[3],max(-1,line[4]),1],choices)

    def test_endpoint(self):
        items = list(fixtures())
        self.assertEqual(len(items),480)
        for r,s,acts in items:
            self.assertTrue(eligible(r))
            for a,b,op in zip(s,s[1:],acts):
                self.assertEqual(step(a,op),b)
            names = words(r[1].splitlines()[0])[1::2]
            self.assertEqual(sum(s[-1][names.index(w)] for w in words(r[2]) if w in names),int(r[3][r[4]]))
        for (r,s,a),(_,states,_) in zip(unseen(),items[320:],strict=True):
            self.assertTrue(eligible(r))
            self.assertEqual(s[-1],states[2])
            self.assertEqual(sum(i!=j for i,j in zip(s[0],s[-1])),3)

    def test_loss(self):
        x = torch.zeros(2,11,requires_grad=True)
        choices = torch.tensor([[[2,1,-1,1],[3,1,-1,0]],[[-1]*4,[-1]*4]])
        loss = transition_loss((x,None,torch.zeros(2,2,4)),choices)
        loss.backward()
        self.assertLess(x.grad[0,2],0)
        self.assertGreater(x.grad[0,3],0)
        self.assertEqual(float(x.grad[1].abs().sum()),0.)

    def test_advantage(self):
        small = [np.zeros((20,11)),np.zeros((20,4,3)),np.zeros((20,2,4))]
        expert = [x.copy() for x in small]
        expert[0][:,1] = 4
        y = np.ones(20)
        a = np.zeros(20)
        self.assertTrue((features(small)@fit(small,expert,y,a,a)>.05).all())
        self.assertTrue((features(small)@fit(small,small,y,a,a)<.05).all())

    def test_artifacts(self):
        for name,digest in json.loads((OUT/'checksums.json').read_text()).items():
            verify(OUT/name,digest)
        for key in ('ettin','base','know'):
            for seed in SEEDS:
                net = Ground(256 if key=='ettin' else 2560)
                net.load_state_dict(load_file(str(OUT/f'{key}-{seed}.safetensors')))
                if key!='ettin':
                    self.assertTrue(callable(gate(key,seed)))
        metrics = json.loads((OUT/'metrics.json').read_text())['metrics']
        self.assertEqual(len(metrics),12)
        for model in metrics.values():
            self.assertEqual(len(model['runs']),3)
            self.assertEqual(model['mean']['unseen']['final'],0)
            for task in model['mean'].values():
                self.assertEqual(task['simulator_mismatch'],0)
