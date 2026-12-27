from unittest import TestCase

import torch
from torch.nn import functional as F

from experiments.prism04_eval import metrics
from experiments.prism_data import evaluation, training
from experiments.vprism04 import (BATCH, INTERVAL, REPLAY_BATCHES, TOTAL,
                                  make_head, replay_loss)


class Prism04Tests(TestCase):
    def test_matched_heads(self):
        torch.manual_seed(17)
        jepa = make_head("jepa")
        torch.manual_seed(17)
        ce = make_head("ce")
        for a,b in zip(jepa[:-1].parameters(), ce[:-1].parameters(), strict=True):
            self.assertTrue(torch.equal(a,b))
        x = torch.randn(3,512)
        self.assertEqual(jepa(x).shape,(3,4,256))
        self.assertEqual(ce(x).shape,(3,4,8))

    def test_teacher_has_no_gradient(self):
        y = torch.tensor([0,1])
        logits = torch.tensor([[2.,1.],[1.,2.]],requires_grad=True)
        teacher = logits.detach().clone().requires_grad_()
        same = replay_loss(logits,y,teacher)
        self.assertTrue(torch.allclose(same,.5*F.cross_entropy(logits,y),atol=1e-6))
        other = replay_loss(logits,y,teacher.flip(1))
        self.assertGreater(other.item(),same.item())
        other.backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(logits.grad.abs().sum().item(),0)

    def test_replay_does_not_use_test_prompts(self):
        self.assertEqual(BATCH*INTERVAL*REPLAY_BATCHES,TOTAL)
        reserved = {(r[0],str(r[1])) for _,rows in evaluation() for r in rows}
        counts = [0,0]
        for r in training(17,REPLAY_BATCHES):
            self.assertNotIn((r[0],str(r[1])),reserved)
            counts[int(r[3] is None)] += 1
        self.assertEqual(counts,[24576,8192])

    def test_copy_cannot_pass_change_pairs(self):
        before = torch.zeros(4,4,dtype=torch.long)
        target = before.clone()
        target[::2,1] = 3
        scores = metrics(before,target,before)
        self.assertEqual(scores["exact"],.5)
        self.assertEqual(scores["changed"],0.)
        self.assertEqual(scores["pair"],0.)
        self.assertEqual(metrics(before,target,target)["pair"],1.)
