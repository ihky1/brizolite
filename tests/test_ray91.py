import unittest
from experiments.ray91_data import evaluate,generate,HELD
from experiments.ray91_eval import prompts,apply,volumes


class Programs(unittest.TestCase):
    def test_stack(self):
        for p in ([],[0],[1,2],[9],[1,10],[1,0,7],[20]):
            self.assertIsNone(evaluate(p))
        self.assertEqual(evaluate([1,3,9]),5)
        self.assertEqual(evaluate([5,1,8]),1)
        self.assertEqual(evaluate([1,7,2,10]),12)
        self.assertEqual(evaluate([1,1,10]),0)

    def test_split(self):
        held = {q for q,p in prompts()}
        for q,p in generate():
            self.assertNotIn(q,held)
            self.assertEqual(len(p),7)
            self.assertNotIn(evaluate(p),(None,0,15))
            code = [x for x in p if x]
            self.assertFalse(code[-1]==10 and code[1:2]==[7])
            for i,t in enumerate(code):
                if t==9 and max(code[i-2:i])<=6:
                    self.assertNotIn(tuple(sorted(code[i-2:i])),HELD)

    def test_binding_and_ties(self):
        self.assertEqual(apply(5,[4,7,2,9]).tolist(),[1,0,0,1])
        self.assertEqual(apply(1,volumes(["r","y","b","","","",""])).tolist(),[1,0,0,0])
        self.assertEqual(apply(None,[4,7,2,9]).tolist(),[-1]*4)
