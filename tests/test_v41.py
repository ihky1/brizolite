from random import Random
import unittest

from brizolite.schedule_v41 import stages


class ScheduleTests(unittest.TestCase):
    def test_exact_v4_replay_and_full_coverage(self):
        first, prefix, tail, *rest = stages()
        expected = list(range(50_000))
        Random(400).shuffle(expected)
        self.assertEqual(first, expected)
        self.assertEqual(prefix, Random(401).sample(expected, 9808))
        self.assertEqual((len(first)+63)//64 + (len(prefix)+63)//64, 936)
        epochs = [first, prefix + tail, *rest]
        self.assertEqual(len(epochs), 6)
        for data in epochs:
            self.assertEqual(sorted(data), list(range(50_000)))
        self.assertEqual(sum((len(s)+63)//64 for s in stages()), 4692)
