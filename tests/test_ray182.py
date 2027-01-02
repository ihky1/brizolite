import unittest
import numpy as np
from experiments.ray182_data import words,stories,challenge,eligible,KINDS,SEEDS,OUT
from experiments.ray182_predict import header,parse_line,answer,executor,execute,symbolic
from experiments.ray_v182 import Ground,objective,torch,verify,json


def mocked(line):
    text,k,tags,a,b = line
    roles = np.zeros((2,len(tags)))
    if a>=0:
        roles[0,a] = 4
    if b>=0:
        roles[1,b] = 4
    return np.eye(len(KINDS))[k],np.eye(3)[tags],roles


class GroundTest(unittest.TestCase):
    def test_curriculum(self):
        for length in (0,1,2,4,6):
            for story in stories(length,30):
                names,values = header(story[0][0],mocked(story[0]))
                self.assertEqual(len(set(names)),4)
                self.assertEqual(len(values),4)
                self.assertEqual(len(story),length+1+int(length>0))
                for line in story[1:-1]:
                    op,a,b = parse_line(line[0],mocked(line),names)
                    self.assertIn(op,range(11))
                    self.assertEqual(names[a],words(line[0])[line[-2]])
                    if line[-1]!=-100:
                        self.assertEqual(names[b],words(line[0])[line[-1]])
                if length:
                    line = story[-1]
                    query = parse_line(line[0],mocked(line),names,True)
                    self.assertEqual(query[0],KINDS[line[1]])

    def test_direction(self):
        rows = list(challenge())
        self.assertEqual(len(rows),480)
        for a,b,c,d in zip(*(rows[i::4] for i in range(4))):
            self.assertEqual(a[1:],b[1:])
            self.assertEqual(c[1:],d[1:])
            self.assertNotEqual(a[1][-1],c[1][-1])
            self.assertNotEqual(a[0][-1],c[0][-1])
            self.assertTrue(eligible(a[0]))
        self.assertFalse(eligible(('choice','Two objects.','Which?',[],None)))

    def test_lookup(self):
        memory = dict(names=['A','B','C','D'],initial=[1,4,2,3])
        final = [4,2,3,1]
        self.assertEqual(answer(memory,final,('sum',0,1),['3','6']),1)
        self.assertEqual(answer(memory,final,('original',0,0),memory['names']),3)
        self.assertEqual(answer(memory,final,('owner',2,None),memory['names']),1)
        with self.assertRaises(ValueError):
            answer(memory,[1,1,2,2],('owner',2,None),memory['names'])

    def test_execution(self):
        cases = [dict(initial=[1,2,3,4],actions=[(8,0,1),(0,1,2)]),
                 dict(initial=[2,4,1,3],actions=[(9,1,0),(6,2,2)])]
        self.assertEqual(execute(executor(),cases),[symbolic(x) for x in cases])

    def test_initial_only(self):
        net = Ground(16)
        mask = torch.tensor([[True,True,False]])
        out = net(torch.randn(1,3,16),mask)
        self.assertTrue((out[-1][:,:,2]==-1e4).all())
        loss = objective(out,torch.tensor([0]),torch.tensor([[1,2,-100]]),torch.tensor([[-100,-100]]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(net.token.weight.grad.abs().sum()>0)

    def test_constraints(self):
        names = ['Ada','Ben','Leo','Tom']
        scores = mocked(('Ada gains 2',1,[1,0,2],0,-100))
        scores[0][2] = .5
        with self.assertRaises(ValueError):
            parse_line('Ada gains 2',scores,names)
        self.assertEqual(parse_line('Ada gains 2',scores,names,constrained=True),(5,0,0))

    def test_artifacts(self):
        from safetensors.torch import load_file
        checks = json.loads((OUT/'checksums.json').read_text())
        for file,digest in checks.items():
            verify(OUT/file,digest)
        metrics = json.loads((OUT/'metrics.json').read_text())['metrics']
        predictions = json.loads((OUT/'predictions.json').read_text())
        for key in ('base','know','ettin'):
            net = Ground(256 if key=='ettin' else 2560)
            for seed in SEEDS:
                name = f'{key}-{seed}'
                net.load_state_dict(load_file(str(OUT/(name+'.safetensors'))))
                for panel,n in [('world',720),('payment',480)]:
                    result = metrics[key]['runs'][str(seed)][panel]
                    answers = predictions[name][panel]['predictions']
                    self.assertEqual(len(answers),n)
                    self.assertEqual(answers.count(-1),result['unhandled'])
                    self.assertEqual(result['simulator_mismatch'],0)
