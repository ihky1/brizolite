"""Group by scene, criterion, person. Preserve four unseen rank masks."""
from hashlib import sha256
from random import Random
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from itertools import islice
import json
import numpy as np
from experiments.ray8_data import WIDTH,encode

ROOT = Path("runs/ray84")
TRAIN = "Ada Ben Cody Dawn Eli Finn Gina Hank Ivy Jack Kai Lena Leo Nell Paul Zoe".split()
TEST = "Arlo Belle Cole Dina Ella Fred Gwen Iris Juan Kira Lyle Mila Noel Owen Ruth Theo".split()
HELD = ("first_third","second_fourth","extremes","middle")
TEMPLATES = [
    ("finish first or third","place either first or third"),
    ("finish second or fourth","place either second or fourth"),
    ("finish first or last","place at either extreme of the standings"),
    ("finish second or third","place in one of the two middle spots")]
MASKS = [(1,3),(2,4),(1,4),(2,3)]
ORD = ["first","second","third","fourth"]


def scene(r,test=False):
    names = r.sample(TEST if test else TRAIN,4)
    nums = r.sample(range(1,10),4)
    doc = "Scores: "+", ".join(f"{n} {v}" for n,v in zip(names,nums))
    return doc,names,[sorted(nums,reverse=True).index(v)+1 for v in nums]


def train_groups(r):
    while True:
        doc,names,ranks = scene(r)
        rules = []
        for i,word in enumerate(ORD,1):
            rules.append((r.choice([f"finish {word}",f"place {word}",f"come in {word}"]),{i}))
            rules.append((f"finish anywhere except {word}",set(range(1,5))-{i}))
        for i,j in [(1,2),(3,4)]:
            rules.append((r.choice([f"finish {ORD[i-1]} or {ORD[j-1]}",
                                    f"place either {ORD[j-1]} or {ORD[i-1]}",
                                    "finish in the "+("top" if i==1 else "bottom")+" two"]),{i,j}))
        first = r.choice(rules)
        second = r.choice([v for v in rules if len(v[1])==len(first[1]) and v!=first])
        r.shuffle(names_order:=list(range(4)))
        yield [(doc,f"Did {names[i]} {q}?",0,int(ranks[i] in mask))
               for q,mask in (first,second) for i in names_order]


def panel():
    r = Random(8401)
    for _ in range(200):
        doc,names,ranks = scene(r,True)
        for mask,templates in zip(MASKS,TEMPLATES):
            for q in templates:
                for n,k in zip(names,ranks):
                    yield doc,f"Did {n} {q}?",int(k in mask)


def pack():
    from transformers import AutoTokenizer
    ROOT.mkdir(exist_ok=True,parents=True)
    tok = AutoTokenizer.from_pretrained(".ettin")
    rng = np.random.default_rng(84)
    gen = train_groups(Random(84))
    parts = []
    for _ in range(125):
        docs,qs,t,y = map(list,zip(*(row for group in islice(gen,512) for row in group)))
        parts.append(np.column_stack((encode(tok,docs,qs),t,y)).astype("<u2"))
    with ZipFile("runs/ray81/data.zip") as old,ZipFile("runs/ray83/data.zip") as prev:
        with old.open("teacher.jsonl") as stream:
            teacher = b"".join(islice(stream,64000))
        with old.open("train.bin") as stream:
            parts.append(np.frombuffer(stream.read(64000*(WIDTH+2)*2),dtype="<u2").reshape(-1,WIDTH+2))
        rows = np.frombuffer(prev.read("train.bin"),dtype="<u2").reshape(-1,WIDTH+2)
        assert sha256(rows).hexdigest()==json.loads(prev.read("manifest.json"))["sha256"]
        for lo,hi,n in [(0,640000,64000),(640000,1040000,64000),(1240000,1280000,32000),(1280000,1600000,64000)]:
            parts.append(rows[lo+rng.choice(hi-lo,n,replace=False)])
        cal = prev.read("cal.json")
    x = np.vstack(parts)
    assert x.shape==(800000,WIDTH+2)
    meta = dict(sha256=sha256(x).hexdigest(),unique=len(set(map(bytes,x))),teacher=sha256(teacher).hexdigest())
    with ZipFile(ROOT/"data.zip","w",ZIP_DEFLATED,compresslevel=1) as z:
        z.writestr("train.bin",x.tobytes())
        z.writestr("teacher.jsonl",teacher)
        z.writestr("cal.json",cal)
        z.writestr("manifest.json",json.dumps(meta))
    print(meta)


if __name__=="__main__":
    pack()
