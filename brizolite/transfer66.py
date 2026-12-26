"""Balanced paired questions. Separate operations and vocabulary at test time."""
from random import Random
from .data import validate

TRAIN = ("threshold","maximum","adjacent","unique")
HELD = ("parity","between","sum","alphabetical")


def task(name,words,nums):
    a,b,c,d = words
    x,y,z,_ = nums
    scores = ", ".join(f"{w} {n}" for w,n in zip(words,nums))
    if name=="threshold":
        return scores,x>=5,f"Did {a} score at least five?",f"Is the score for {a} five or more?"
    if name=="maximum":
        return scores,x>max(nums[1:]),f"Did {a} win outright?",f"Was {a} ahead of everyone else?"
    if name=="unique":
        return scores,len(set(nums))==4,"Are all four scores distinct?","Did everyone get a different score?"
    if name=="adjacent":
        return "Queue: "+", ".join(words),True,f"Is {b} next to {a}?",f"Are {a} and {b} neighbors in line?"
    if name=="parity":
        return scores,x%2==0,f"Is the score for {a} even?",f"Can you divide the score of {a} by two without a remainder?"
    if name=="between":
        return scores,min(y,z)<x<max(y,z),f"Is {a} strictly between {b} and {c} in score?",f"Did {a} beat one of {b} and {c} and lose to the other?"
    if name=="sum":
        return scores,x+y>z,f"Do {a} and {b} together outscore {c}?",f"Is the total for {a} and {b} above the score of {c}?"
    if name=="alphabetical":
        return "Roster: "+", ".join(words),a<b,f"Does {a} come before {b} alphabetically?",f"Would a dictionary put {a} earlier than {b}?"
    raise ValueError(name)


def examples(test=False,familiar=False):
    pool = ("Fern Iris Jade Luis Nora Omar Ravi Wren Ezra Tess Hugo Zane" if test else
            "Ada Ben Cody Dawn Eli Finn Gina Hank Ivy Jack Kai Lena").split()
    seen = set()
    for name in HELD if test and not familiar else TRAIN:
        rng = Random(("66dev/" if familiar else "66/")+name)
        for i in range(160 if test else 400):
            while True:
                words = rng.sample(pool,4)
                nums = [rng.randint(1,9) for _ in words]
                first,second = words[:2]
                text,truth,q,r = task(name,words,nums)
                if name=="adjacent":
                    rng.shuffle(words)
                    text = "Queue: "+", ".join(words)
                    truth = abs(words.index(first)-words.index(second))==1
                elif name=="alphabetical":
                    rng.shuffle(words)
                    text = "Roster: "+", ".join(words)
                else:
                    fields = text.split(", ")
                    rng.shuffle(fields)
                    text = "Scores: "+", ".join(fields)
                if truth==bool(i%2) and text not in seen:
                    seen.add(text)
                    break
            source = f"transfer66-{name}-{i}"
            for j,prompt in enumerate((q,r)):
                query = dict(type="noul",instructions=prompt,criteria={"true":"Yes","false":"No"},open_set=False)
                row = dict(id=f"{source}/{j}",source=source,domain=name,version=1,state=text,
                           questions={"logic":query},gold={"logic":str(truth).lower()},template="logic",
                           edit=str(j),novel=test,split="test" if test else "train",annotator="transfer66",
                           licence="Apache-2.0",evidence={},null_reason=None)
                validate(row)
                yield row
