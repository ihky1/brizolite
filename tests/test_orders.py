from unittest import TestCase
from experiments.jepa.orders import (FIELDS, STAGES, VALUES, WORDS, examples,
                                     phrases, states, transition)


class OrderTests(TestCase):
    def test_closed_reachable_world(self):
        train, test = states()
        self.assertEqual((len(train), len(test)), (616, 176))
        world = set(train + test)
        self.assertEqual(len(world), 792)
        seen = set()
        queue = [STAGES[0] + ("standard", "home", "plain", "off", "digital")]
        while queue:
            row = queue.pop()
            if row in seen:
                continue
            seen.add(row)
            self.assertEqual(len(row), len(FIELDS))
            self.assertTrue(all(v in choices for v, choices in zip(row, VALUES)))
            queue.extend(transition(row, op) for op in WORDS)
        self.assertEqual(seen, world)

    def test_paired_language(self):
        texts = [p for op in WORDS for p in phrases(op)]
        self.assertEqual(len(set(texts)), 1880)
        for a, b in zip(examples("known"), examples("paraphrase"), strict=True):
            self.assertEqual((a[0], a[1], a[4]), (b[0], b[1], b[4]))
            self.assertLess(a[2], 2)
            self.assertGreaterEqual(b[2], 90)
        self.assertEqual(sum(1 for _ in examples("train")), 1108800)

    def test_conditional_effects(self):
        initial = STAGES[0] + tuple(v[0] for v in VALUES[4:])
        self.assertEqual(transition(initial, "cancel")[3], "none")
        paid = transition(initial, "pay")
        cancelled = transition(paid, "cancel")
        self.assertEqual(cancelled[3], "pending")
        self.assertEqual(transition(cancelled, "refund")[:4], STAGES[10])
        state = paid
        for op in ("pack", "ship", "deliver", "return", "receive", "refund"):
            state = transition(state, op)
            if op == "ship":
                self.assertEqual(transition(state, "office"), state)
                self.assertEqual(transition(state, "cancel"), state)
        self.assertEqual(state, STAGES[7] + initial[4:])
