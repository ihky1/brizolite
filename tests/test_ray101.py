import unittest
import torch
from experiments.ray101_teacher import parse,prompts
from experiments.ray_v101 import split,calibrate,JUDGE,FITS
from experiments.ray101_eval import band


class JudgmentChecks(unittest.TestCase):
    def test_isolation(self):
        for lang in ('French','English','Spanish','Ukrainian'):
            self.assertEqual(split([JUDGE,'How now?','x',1,lang]),split([FITS,'HOW NOW?','',0,lang]))
        self.assertEqual(split(['a','x','one',1,'copa']),split(['a','y','one',0,'copa']))

    def test_tasks(self):
        self.assertEqual(len(list(prompts())),2304)
        self.assertIsNone(parse('unsplit'))
        self.assertEqual(parse('Do I sign up? | I have enough time.'),('Do I sign up?','I have enough time.'))

    def test_calibration(self):
        x = torch.tensor([2.,-2.])
        y = torch.tensor([.6,.4])
        self.assertGreater(calibrate(x,y),1.)
        self.assertEqual([band(v) for v in (.39,.4,.6,.61)],['no','maybe','maybe','yes'])
