"""SCONE ordinal grounding and locked rule pairs. Never package evaluation inputs."""
import json
from hashlib import sha256
from pathlib import Path
from random import Random
from itertools import permutations
from collections import defaultdict, Counter
import re
from zipfile import ZipFile, ZIP_DEFLATED
from experiments.ray94_data import generate as previous, program, WORDS
from experiments.prism08_data import alchemy, ROOT as SCONE, ORD

ROOT = Path("runs/ray95")
TEST_SHA = "257066240b9e03081ee06c5b0dfaa084c46bdf48b577e6d478c18e173005a9b3"
NUM = ORD[:4]+["1st","2nd","3rd","4th"]


def norm(q):
    return " ".join(re.findall(r"[a-z0-9]+",q.lower()))


def explicit(q,indices):
    words = norm(q).split()
    if any(w in words for w in ("right","last","end","fifth","sixth","seventh","5th","6th","7th")):
        return False
    return sorted(NUM.index(w)%4+1 for w in words if w in NUM)==indices


def grouped(rows,exclude=()):
    seen = set(exclude)
    groups = defaultdict(list)
    for q,idx in rows:
        key = norm(q)
        if key in seen or not explicit(q,idx) or max(idx)>4 or len(q)>120:
            continue
        seen.add(key)
        groups[tuple(idx)].append(q)
    return groups


def train_groups():
    return grouped((u["text"],sorted(set(x+1 for x in u["label"][1:]))) for u in alchemy("train"))


def code(idx):
    p = list(idx)+([9] if len(idx)==2 else [])
    return p+[0]*(11-len(p))


def generate():
    groups = train_groups()
    keys = [k for k,v in groups.items() if len(v)>=2]
    r = Random(95)
    rows = list(previous())
    for i in range(0,len(rows),40):
        for j in (i,i+2):
            k = r.choice(keys)
            rows[j:j+2] = [(q,code(k)) for q in r.sample(groups[k],2)]
    return rows


def tangrams(path):
    for scene in json.loads(path.read_bytes()):
        for u in scene["utterances"]:
            actions = [a.split() for a in u["actions"]]
            ops = [a[0] for a in actions]
            if ops==["remove"]:
                idx = [int(actions[0][1])]
            elif ops==["remove","remove","insert","insert"]:
                idx = sorted(int(a[1]) for a in actions[2:])
            else:
                continue
            yield u["instruction"].strip(),idx


def human(path,seen):
    groups = grouped(tangrams(path),seen)
    r = Random(950)
    for size,name in [(1,"remove"),(2,"swap")]:
        rows = []
        for idx,qs in sorted(groups.items()):
            if len(idx)!=size:
                continue
            r.shuffle(qs)
            rows.extend((q,code(idx)) for q in qs[:len(qs)//2*2])
        yield name,rows


def blind():
    # Keep novel frames fixed before opening the test labels.
    for name,kinds,frames in [
        ("tickets",(0,1),[("Tickets go to {a} and {b}.","A ticket is yours if you finish {a} or {b}."),
                           ("Tickets go to everyone apart from {a} and {b}.","You miss out on a ticket if you finish {a} or {b}.")]),
        ("conditions",(2,3),[("Check both boxes to pass: {a}, {b}.","A pass requires {a} plus {b}."),
                              ("Check exactly one box to pass: {a}, {b}.","A pass requires {a} or {b}, but satisfying both fails.")]),
        ("veto",(4,5),[("You need {a}. Being {b} vetoes it.","The subset of {a} outside {b} wins."),
                       ("The sole veto is being {a} and {b} together.","You lose only when you are both {a} and {b}.")])]:
        rows = []
        for a,b in permutations(range(1,7),2):
            if name=="tickets":
                if max(a,b)>4:
                    continue
            elif not (a<=4<b and (a-1)//2==b-5 or b<=4<a and (b-1)//2==a-5):
                continue
            for k,phrases in zip(kinds,frames):
                rows.extend((q.format(a=WORDS[a],b=WORDS[b]),program(a,b,k)) for q in phrases)
        yield name,rows


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    rows = generate()
    blob = json.dumps(rows).encode()
    texts = {norm(q) for q,p in rows}
    print(len(rows),len(texts),sha256(blob).hexdigest())
    print({k:len(v) for k,v in train_groups().items()})
    print([(k,len(v)) for k,v in human(ROOT/"dev.json",texts)])
    print([(k,len(v)) for k,v in blind()])
    with ZipFile(ROOT/"data.zip","w",ZIP_DEFLATED) as z:
        z.writestr("rows.json",blob)
