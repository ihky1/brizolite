"""Domain-paired semantic pretraining and position binding."""
from pathlib import Path
from random import Random
from itertools import permutations
from hashlib import sha256
import json
from zipfile import ZipFile, ZIP_DEFLATED
from experiments.ray95_data import generate as replay, norm, NUM, ROOT as OLD, TEST_SHA
from experiments.ray91_data import evaluate

ROOT = Path("runs/ray96")
OBJECTS = ("keys","lights","runners","tokens","boxes","records","songs","buttons","cars","doors","cards","sensors")
FRAMES = [
 ("Mark the {a} and {b} {n}","Link the {a} and {b} {n}","Connect {a} with {b} among the {n}","For these {n}, select {a} or {b}"),
 ("Ignore the {a} and {b} {n}","Leave out {a} and {b} from the {n}","For these {n}, allow neither {a} nor {b}","Skip both {a} and {b} among the {n}"),
 ("Keep the {a} of the {n}","Mark only {a} among the {n}","Choose the {a} from these {n}","Select {a} in the list of {n}"),
 ("Skip the {a} of the {n}","All {n} except the {a}","Exclude the {a} from the {n}","Everything but {a} among the {n}")]


def varied(i,r):
    a,b = sorted(r.sample(range(1,5),2))
    names = r.sample(OBJECTS,2)
    for k in ((0,1) if i%4 else (2,3)):
        p = ([a,b,9] if k<2 else [a])+([7] if k%2 else [])
        for n,frame in zip(names,r.sample(FRAMES[k],2)):
            def word(j):
                return r.choice([NUM[j-1],NUM[j+3],NUM[j-1],
                                 ("last" if j==4 else NUM[4-j]+" from the right")])
            q = r.choice(["","Of four, ","With four items, "])+frame.format(a=word(a),b=word(b),n=n)
            yield q,p+[0]*(11-len(p))


def generate():
    r = Random(96)
    return replay()+[row for i in range(4000) for row in varied(i,r)]


def blind():
    for name,pairs in [
        ("devices",(("Pair the {a} and {b} satellites.","Assign a channel to satellites {a} and {b}."),
                    ("Disable every satellite in positions {a} and {b} and keep the rest.","Enable all satellites apart from {a} and {b}."))),
        ("relative",(("Highlight {a} and {b} on the shelf.","On the shelf, {a} and {b} are the desired slots."),
                     ("Take all shelf slots other than {a} and {b}.","Omit positions {a} and {b} on the shelf."))),
        ("exceptions",(("Admission is restricted to {a} and {b}.","No one gets in unless they finish {a} or {b}."),
                       ("Admission is denied to {a} and {b} alone.","Everyone gets in unless they finish {a} or {b}.")))]:
        rows = []
        for a,b in permutations(range(1,5),2):
            def word(j):
                return NUM[4-j]+" from the right" if name=="relative" else NUM[j-1]
            for k,phrases in enumerate(pairs):
                for frame in phrases:
                    rows.append((frame.format(a=word(a),b=word(b)),[a,b,9]+[7]*k))
        yield name,rows


def implicit():
    path = OLD/"test.json"
    assert sha256(path.read_bytes()).hexdigest()==TEST_SHA
    rows = []
    for scene in json.loads(path.read_bytes()):
        state = scene["initial_env"]
        for u in scene["utterances"]:
            actions = [a.split() for a in u["actions"]]
            ops = [a[0] for a in actions]
            q = u["instruction"].strip()
            count = len(state.split())
            state = u["after_env"]
            if count!=4 or not set(norm(q).split()).intersection({"last","rightmost","leftmost","right","left"}):
                continue
            if ops==["remove"]:
                p = [int(actions[0][1])]
            elif ops==["remove","remove","insert","insert"]:
                p = sorted(int(a[1]) for a in actions[2:])+[9]
            else:
                continue
            if any(w in norm(q).split() for w in ("again","step","previous","undo","them","same","it")):
                continue
            rows.append((q,p))
    return rows


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    rows = generate()
    blob = json.dumps(rows).encode()
    print(len(rows),len(set(q for q,_ in rows)),sha256(blob).hexdigest())
    with ZipFile(ROOT/"data.zip","w",ZIP_DEFLATED) as z:
        z.writestr("rows.json",blob)
