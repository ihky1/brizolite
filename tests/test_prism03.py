from unittest import TestCase

from experiments.prism03_data import (
    ACTIONS, STATES, WORLDS, adaptation, command, transition,
)


class Prism03Tests(TestCase):
    def test_transitions(self):
        self.assertEqual(len(STATES),4096)
        for w, (_,_,kind) in enumerate(WORLDS[:8]):
            self.assertEqual(len({command(w,a) for a in ACTIONS[kind]}),64)
        state = (3,6,0,1)
        self.assertEqual(transition(state,("move",0,1,2)), state)
        self.assertEqual(transition(state,("move",0,1,1)), (2,7,0,1))
        self.assertEqual(transition(state,("all",0,2,0)), (0,6,3,1))
        self.assertEqual(transition(state,("all",0,1,0)), state)
        self.assertEqual(transition(state,("copy",0,2,0)), (3,6,3,1))
        self.assertEqual(transition(state,("max",0,1,0)), state)
        self.assertEqual(transition(state,("max",1,0,0)), (6,6,0,1))

    def test_paired_transfer(self):
        for kind in ACTIONS:
            test = adaptation(kind,0,True)
            alternate = adaptation(kind,0,True,True)
            self.assertEqual(len(test),1024)
            self.assertEqual([x[2] for x in test],[x[2] for x in alternate])
            def state(row):
                return row[0].split(". ")[0]
            reserved = set(map(state,test))
            self.assertEqual(len(reserved),512)
            for x,y in zip(test,alternate):
                self.assertEqual(state(x),state(y))
                self.assertNotEqual(x[0],y[0])
            for seed in (17,29,43):
                pool = adaptation(kind,seed)
                self.assertEqual(len(pool),512)
                self.assertFalse(set(map(state,pool)) & reserved)
                for x,y in zip(pool[::2],pool[1::2]):
                    self.assertEqual(state(x),state(y))
                    self.assertEqual((x[2],y[2]),(True,False))
                    self.assertFalse(any(x[0].startswith(w[0]) for w in WORLDS[:8]))
