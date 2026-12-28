"""Frozen new operations. Never included in the Modal bundle."""
from random import Random
from experiments.ray83_data import HELD


def fresh():
    seen = set()
    for family in HELD:
        r = Random("semantic83/"+family)
        for i in range(200):
            truth = bool(i%2)
            while True:
                names = r.sample("Alba Cora Dora Elsa Enzo Finn Hank Ivo Jill Karl Liam Mina Noah Otis Pia Rita".split(),4)
                a,b,c,d = names
                nums = r.sample(range(1,10),4)
                if family=="runner_up":
                    label = nums[0]==sorted(nums)[-2]
                    qs = (f"Did {a} finish second?",f"Was exactly one score higher than {a}'s?")
                elif family=="equal_ends":
                    nums[-1 if truth else r.choice((1,2))] = nums[0]
                    label = nums[0]==nums[-1]
                    qs = ("Are the first and last scores equal?","Do the two ends of this list show the same number?")
                elif family=="gap":
                    label = abs(nums[0]-nums[1])==1
                    qs = (f"Are {a} and {b} one point apart?",f"Is the difference between {b} and {a} exactly one point in magnitude?")
                else:
                    label = (nums[0]>nums[1])!=(nums[2]>nums[3])
                    qs = (f"Is exactly one statement true: {a} beat {b}, {c} beat {d}?",
                          f"Did just one of these happen: {b} lost to {a}, {d} lost to {c}?")
                if family!="equal_ends":
                    pairs = list(zip(names,nums))
                    r.shuffle(pairs)
                else:
                    pairs = list(zip(names,nums))
                doc = "Scores: "+", ".join(f"{n} {v}" for n,v in pairs)
                if label==truth and doc not in seen:
                    seen.add(doc)
                    break
            for q in qs:
                yield family,doc,q,truth
