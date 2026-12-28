"""Quartets: two readings, two realizations each, with matched operands."""
from itertools import product, permutations
from random import Random
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
import json
from experiments.ray93_data import generate as replay, VOCAB
from experiments.ray91_data import evaluate

ROOT = Path("runs/ray94")
# Negate the whole disjunction or one operand, never silently change scope.
SHAPES = ((9,), (9,7), (8,), (10,), (7,8), (8,7))
PAIRS = ((0,1),(2,3),(4,5),(0,3),(2,5),(1,4))
WORDS = ("","first","second","third","fourth","in the top two","in the bottom two")
TEXT = (
 ("Only {a} and {b} qualify", "Accept {a} or {b}", "At least one of {a} and {b}", "Allow either {a} or {b} or both"),
 ("Neither {a} nor {b} qualifies","Exclude both {a} and {b}", "Reject anyone who is {a} or {b}", "No place among {a} and {b} qualifies"),
 ("Both {a} and {b} must hold","Require {a} as well as {b}", "Satisfy each of {a} and {b}", "Require {a} and also {b}"),
 ("Exactly one of {a} and {b}", "Either {a} or {b} but not both", "One and only one of {a} and {b}", "Require {a} or {b} exclusively"),
 ("Require {a} but not {b}","Accept {a} except {b}", "Keep {a} and exclude {b}", "Must be {a} without being {b}"),
 ("Not both {a} and {b}", "Exclude the intersection of {a} and {b}", "Reject only if both {a} and {b} hold", "Anything except satisfying both {a} and {b}"))
PREFIX = ("","Rule: ","To win, ","For the final round: ","Filter: ","On the leaderboard: ","For this selection: ")


def program(a,b,k):
    return [a,b,*SHAPES[k]]


def generate():
    r = Random(94)
    previous = list(replay())
    indices = r.sample(range(len(previous)//2),16000)
    for i in range(8000):
        for j in indices[i*2:i*2+2]:
            yield from previous[2*j:2*j+2]
        x,y = PAIRS[i%len(PAIRS)]
        while True:
            a,b = r.sample(range(1,7),2)
            if evaluate(program(a,b,x))!=evaluate(program(a,b,y)):
                break
        prefix = r.choice(PREFIX)
        for k in (x,y):
            p = program(a,b,k)
            for template in r.sample(TEXT[k],2):
                q = prefix+template.format(a=WORDS[a],b=WORDS[b])+r.choice(["",".","!"])
                yield q,p+[0]*(11-len(p))


def fresh():
    # Held-out constructions. Reverse the operand order in one difference phrase.
    templates = (
        ("A pass goes to those who are {a} or {b}.","The permitted finishes are {a} and {b}."),
        ("Disqualify anyone placing {a} or {b}.","All positions other than {a} and {b} pass."),
        ("The two conditions {a} and {b} are jointly required.","You need {a} together with {b}."),
        ("Pass when just one holds: {a}, {b}.","Meet {a} or {b}, never the two together."),
        ("Start with {a}, then remove {b}.","Disallow {b} even if {a}, and require {a}."),
        ("Fail only on meeting {a} and {b} together.","It is forbidden to satisfy {a} and {b} simultaneously."))
    for name,kinds in [("lists",(0,1)),("overlap",(2,3)),("scope",(4,5))]:
        rows = []
        for a,b in permutations(range(1,7),2):
            if name=="lists" and max(a,b)>4:
                continue
            if name!="lists" and not evaluate([a,b,8]):
                continue
            for k in kinds:
                for q in templates[k]:
                    rows.append((q.format(a=WORDS[a],b=WORDS[b]),program(a,b,k)))
        yield name,rows


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    rows = list(generate())
    blob = json.dumps(rows).encode()
    print(len(rows),len(set(q for q,_ in rows)),sha256(blob).hexdigest())
    with ZipFile(ROOT/"data.zip","w",ZIP_DEFLATED) as z:
        z.writestr("rows.json",blob)
