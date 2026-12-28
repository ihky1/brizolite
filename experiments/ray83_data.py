"""Semantic Transfer. Fresh balanced pairs and SQuAD evidence groups."""
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from experiments.ray81_data import ROOT as PREV, squad_groups, bool_split, questions, snli, WIDTH, encode

ROOT = Path("runs/ray83")
SIZES = dict(pairs=640000,ranking=400000,nli=200000,boolq=40000,replay=320000)
NAMES = "Amy Bill Cam Dan Ed Fay Gil Holly Ian Jay Kate Leo May Nell Paul Rex Sue Toby Vic Zoe".split()
TOPICS = [
    ("radio printer camera phone tablet speaker","working","broken"),
    ("gym kitchen hall library cafe office","open","closed"),
    ("order shipment delivery letter package box","delivered","in transit"),
    ("card pass license permit ticket coupon","valid","expired"),
    ("chair table room suite desk seat","reserved","free"),
    ("device switch lamp bulb light motor","on","off"),
    ("drawer safe door gate cabinet locker","locked","unlocked"),
    ("player runner student driver guest visitor","present","absent"),
    ("alert email memo note report message","read","unread"),
    ("shirt coat sweater jacket scarf hat","available","sold out")]
HELD = ("runner_up","equal_ends","gap","reverse_pair")


def wording(r):
    words,pos,neg = r.choice(TOPICS)
    x,y = r.sample(words.split(),2)
    a,b = r.choices([True,False],k=2)
    for i in range(2):
        sx,sy = pos if a else neg,pos if b else neg
        intro = r.choice(["Here's the latest.","I just checked.","According to Jo,","Today,","We heard that",""])
        clauses = [f"the {x} is {sx}",f"the {y} is {sy}"]
        r.shuffle(clauses)
        state = intro+" "+r.choice([" and ",". Meanwhile, ",", while "]).join(clauses)+"."
        prompt = r.choice([f"Is the {x} {pos}?",f"Would you say the {x} is {pos}?",
                           f"Based on this, is the {x} {pos}?",f"The {x} is {pos}, correct?",
                           f"Can you confirm that the {x} is {pos}?",f"Does this mean the {x} is {pos}?"])
        yield state.strip(),prompt,0,int(a)


def numeric(r):
    names = r.sample(NAMES,4)
    a,b = names[:2]
    op = r.randrange(5)
    want = r.randrange(2)
    while True:
        nums = r.choices(range(1,10),k=4)
        x,y = nums[:2]
        t = r.randint(2,8)
        label,q,p = [
            (x>y,f"Did {a} beat {b}?",f"Did {b} score less than {a}?"),
            (x==y,f"Did {a} tie with {b}?",f"Do {a} and {b} have the same score?"),
            (x<t,f"Did {a} score below {t}?",f"Is the score for {a} less than {t}?"),
            (x==t,f"Is {a}'s score {t}?",f"Did {a} get exactly {t} points?"),
            (x<min(nums[1:]),f"Was {a} last outright?",f"Did everyone else outscore {a}?")][op]
        if label==want:
            break
    fields = [f"{k} {v}" for k,v in zip(names,nums)]
    for prompt in (q,p):
        r.shuffle(fields)
        yield "Scores: "+", ".join(fields),prompt,0,want


def changed(r):
    a,b,c = r.sample(NAMES,3)
    x,y,z = r.sample("pear plum orange apple cherry melon berry fig".split(),3)
    verb = r.choice(("chose","bought","picked","ordered","sold"))
    query = f"Did {a} {dict(chose='choose',bought='buy',picked='pick',ordered='order',sold='sell')[verb]} the {x}?"
    for flag in r.sample([0,1],2):
        clauses = [f"{n} {verb} the {v}." for n,v in zip((a,b,c),(x,y,z) if flag else (y,x,z))]
        r.shuffle(clauses)
        yield " ".join(clauses),query,0,flag


def pairs(r):
    while True:
        yield from r.choice((wording,wording,numeric,numeric,changed))(r)


def evidence(r):
    groups,_ = squad_groups()
    while True:
        r.shuffle(groups)
        for doc,q,a,neg in groups:
            query = r.choice([q,q+" "+a,a+" — "+q,q.replace("?","")+" "+a])
            prefix = r.choice(["Is this relevant to the claim: "]*3+["Evidence for: ",""])
            for i,text in enumerate([doc,neg[0],*r.sample(neg[1:],2)]):
                yield text,prefix+query,1,int(i==0)


def inference(r):
    for doc,h,_,label in snli():
        yield doc,r.choice(["Does the text imply this? ","Does this follow? ","Is this true? ",""])+h,0,label


def replay():
    rng = np.random.default_rng(83)
    for filename,name,ranges in [(PREV/"data.zip","train.bin",[(1900000,2800000),(2800000,3100000),
                (3100000,3600000),(3600000,4800000)]),
                (Path("runs/ray82/extra.zip"),"extra.bin",[(0,1500000),(1500000,3000000),
                (3000000,4500000),(4500000,5000000)])]:
        with ZipFile(filename) as z:
            blob = z.read(name)
            digest = json.loads(z.read("manifest.json" if name=="train.bin" else "extra.json"))["sha256"]
            assert sha256(blob).hexdigest()==digest
            rows = np.frombuffer(blob,dtype="<u2").reshape(-1,WIDTH+2)
            for lo,hi in ranges:
                yield rows[rng.choice(hi-lo,40000,replace=False)+lo]
            del rows,blob


def pack():
    from transformers import AutoTokenizer
    ROOT.mkdir(exist_ok=True,parents=True)
    tok = AutoTokenizer.from_pretrained(".ettin")
    r = Random(83)
    train,cal = bool_split()
    digest = sha256()
    unique = set()
    def write(x):
        digest.update(x)
        unique.update(sha256(row).digest()[:16] for row in x)
        f.write(x.tobytes())
    with ZipFile(ROOT/"data.zip","w",ZIP_DEFLATED,compresslevel=1) as archive:
        with archive.open("train.bin","w") as f:
            for name,gen in zip(list(SIZES)[:-1],[pairs(r),evidence(r),inference(r),questions(train,r)],strict=True):
                for _ in range(SIZES[name]//4000):
                    docs,qs,tasks,y = map(list,zip(*islice(gen,4000)))
                    x = np.empty((4000,WIDTH+2),dtype="<u2")
                    x[:,:WIDTH] = encode(tok,docs,qs)
                    x[:,WIDTH],x[:,-1] = tasks,y
                    write(x)
                print(name,flush=True)
            for block in replay():
                write(block)
        report = dict(sizes=SIZES,unique=len(unique),sha256=digest.hexdigest())
        archive.writestr("cal.json",json.dumps(cal))
        archive.writestr("manifest.json",json.dumps(report))
        print(report)


if __name__=="__main__":
    pack()
