from unittest import TestCase

import torch

from experiments.jepa.orders import WORDS, phrases, states
from experiments.prism_data import HELD, TRAIN, training, evaluation
from experiments.vprism import Prism


class PrismTests(TestCase):
    def test_training_is_paired_and_excludes_blind_actions(self):
        self.assertEqual(set(WORDS) - set(TRAIN), set(HELD))
        allowed = {p for op in TRAIN for p in phrases(op)[:90]}
        train, test = map(set, states())
        self.assertFalse(train & test)
        rows = list(training(17, 480))
        self.assertEqual(len(rows), 15360)
        for i in range(0, len(rows), 32):
            for j in range(i, i+24, 2):
                a, b = rows[j:j+2]
                command = a[0].split(" Request: ")[1]
                self.assertIn(command, allowed)
                self.assertTrue(b[0].endswith(" Request: "+command))
                for row in (a, b):
                    self.assertIn(row[3], train)
                    self.assertEqual(row[2], row[3] != row[4])
                self.assertEqual((a[2], b[2]), (True, False))
            self.assertTrue(all(r[3] is None for r in rows[i+24:i+32]))

    def test_held_out_text_and_states(self):
        test = set(states()[1])
        banks = dict(evaluation())
        for name in ("known", "reword", "unseen", "both"):
            ops = HELD if name in ("both", "unseen") else TRAIN
            allowed = {text for op in ops for text in
                       (phrases(op)[90:] if name in ("both", "reword") else phrases(op)[:90])}
            rows = banks[name]
            self.assertEqual(len({r[0] for r in rows}), len(rows))
            for i, (state, _, y, a, b) in enumerate(rows):
                self.assertIn(a, test)
                self.assertEqual(y, i % 2 == 0)
                self.assertEqual(y, a != b)
                self.assertIn(state.split(" Request: ")[1], allowed)
        for x, y in (("known", "reword"), ("unseen", "both")):
            self.assertEqual({r[3:] for r in banks[x]}, {r[3:] for r in banks[y]})

    def test_predictor_uses_context_and_preserves_shape(self):
        before = torch.randn(4, 9, 256)
        context = torch.randn(4, 512, requires_grad=True)
        predictor = Prism()
        self.assertTrue(torch.equal(before, predictor(context, before)))
        with torch.no_grad():
            predictor.out.weight.fill_(.01)
        predictor(context, before).sum().backward()
        self.assertGreater(context.grad.abs().sum().item(), 0)
