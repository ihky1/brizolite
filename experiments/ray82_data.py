"""Five million additional decisions, packed separately from the v8.1 replay."""
from hashlib import sha256
from itertools import product, islice
import json
from pathlib import Path
from random import Random
import re
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from experiments.ray8_data import WIDTH, action_text, encode
from experiments.prism08_data import ROOT as SCONE, COLORS, volumes, event, history
from experiments.prism09_demo import legal

ROOT = Path("runs/ray82")
SIZES = dict(negation=1500000,tables=1500000,updates=1500000,actions=500000)
OLD = 5000000
PRIOR = "a02a052b61fe127ef707675959b6668bbd3d9bcd39683eb8899b899d6a691874"
NAMES = "Amy Bill Cam Dan Ed Fay Gil Holly Ian Jay Kate Leo May Nell Paul Rex Sue Toby Vic Zoe".split()
ITEMS = "radio ticket bell printer bellbox clock lamp camera badge robot door monitor device phone tablet motor sensor scanner locker switch".split()
PAIRS = (("ready","unready"),("active","inactive"),("visible","hidden"),("on","off"),
         ("connected","disconnected"),("open","closed"),("enabled","disabled"),
         ("available","unavailable"),("working","broken"),("locked","unlocked"))


def negation(rng):
    while True:
        a,b,c = rng.sample(NAMES,3)
        x,y,z = rng.sample(ITEMS,3)
        verb = rng.choice(["buy","fix","rent","use","sell","move","return","inspect","clean","paint"])
        other = rng.choice(["did","did not"])
        order = rng.sample(range(3),3)
        question = rng.choice(["Did {} {verb} the {thing}?","Is it true that {} did {verb} the {thing}?"])
        for yes in (True,False):
            sentences = [f"{a} did {'' if yes else 'not '}{verb} the {x}.",
                         f"{b} {other} {verb} the {y}.",f"{c} did not {verb} the {z}."]
            state = " ".join(sentences[i] for i in order)
            for name,thing,label in [(a,x,yes),(b,y,other=="did")]:
                yield state,question.format(name,verb=verb,thing=thing),0,int(label)


def tables(rng):
    while True:
        x,y,z,w = rng.sample(ITEMS,4)
        pos,neg = rng.choice(PAIRS)
        a,b = f"the {x} is {pos}",f"the {y} is {pos}"
        claims = [a,b,f"it is not true that {a}",f"{a} and {b}",f"{a} or {b}",
                  f"{a} but the {y} is not {pos}",f"exactly one of the {x} and the {y} is {pos}",
                  f"if {a}, then {b}"]
        order = rng.sample(range(4),4)
        fixed = [rng.randrange(2),rng.randrange(2)]
        for p,q in product((False,True),repeat=2):
            facts = [f"The {item} is {pos if flag else neg}." for item,flag in zip((x,y,z,w),(p,q,*fixed))]
            state = " ".join(facts[i] for i in order)
            for text,label in zip(claims,[p,q,not p,p and q,p or q,p and not q,p!=q,not p or q]):
                yield state,"Is this true? "+text+".",0,int(label)


def updates(rng):
    while True:
        x,y,z = rng.sample(ITEMS,3)
        pos,neg = rng.choice(PAIRS)
        first,other = rng.choices((pos,neg),k=2)
        person = rng.choice(NAMES)
        for last in (pos,neg):
            state = (f"{person} saw that the {x} was {first} and the {y} was {other}. "
                     f"Update: the {x} is now {last}. The {z} is {neg}.")
            for item,status in [(x,last),(y,other)]:
                yield state,f"Is the {item} currently {pos}?",0,int(status==pos)


def action_groups(rng):
    scenes = json.loads((SCONE/"train.json").read_text())
    letters = list("rygop")
    pattern = re.compile(r"\b(red|yellow|green|orange|purple)\b",re.I)
    seen = set()
    for epoch in range(20):
        rng.shuffle(scenes)
        for scene in scenes:
            mapping = dict(zip(letters,rng.sample(letters,5) if epoch else letters))
            table = str.maketrans(mapping)
            colors = {COLORS[k]:COLORS[v] for k,v in mapping.items()}
            state = volumes(scene["initial_env"].translate(table))
            past = ""
            for u in scene["utterances"]:
                text = pattern.sub(lambda m:colors[m[0].lower()],u["instruction"].strip())
                after = volumes(u["after_env"].translate(table))
                gold = event(state,after)
                errors = [act for act,nxt in legal(state) if nxt!=after]
                key = (tuple(state),text)
                if len(errors)>=7 and key not in seen:
                    seen.add(key)
                    acts = [gold,*rng.sample(errors,7)]
                    yield dict(state=state,text=text,past=past,acts=acts)
                past = history(text,gold)
                state = after


def actions(rng,output):
    for group in action_groups(rng):
        output.write((json.dumps(group,separators=(",",":"))+"\n").encode())
        for i,act in enumerate(group["acts"]):
            doc,candidate = action_text(group["state"],act)
            yield doc,group["text"]+" "+candidate,3,int(i==0)


def pack():
    from transformers import AutoTokenizer
    ROOT.mkdir(exist_ok=True,parents=True)
    tok = AutoTokenizer.from_pretrained(".ettin")
    rng = Random(82)
    digest = sha256()
    seen = set()
    report = dict(replay_sha256=PRIOR,sizes=SIZES,additional={})
    with ZipFile("runs/ray81/data.zip") as old:
        assert json.loads(old.read("manifest.json"))["sha256"]==PRIOR
        with old.open("train.bin") as f:
            while block:=f.read(16384*(WIDTH+2)*2):
                seen.update(sha256(row).digest()[:16] for row in np.frombuffer(block,dtype="<u2").reshape(-1,WIDTH+2))
    report["replay_unique"] = len(seen)
    with ZipFile(ROOT/"extra.zip","w",ZIP_DEFLATED,compresslevel=1) as archive:
        with archive.open("extra.bin","w",force_zip64=True) as f, (ROOT/"actions.jsonl").open("wb") as stream:
            for name,gen in zip(SIZES,[negation(rng),tables(rng),updates(rng),actions(rng,stream)],strict=True):
                prior = len(seen)
                pos = 0
                for i in range(0,SIZES[name],4096):
                    count = min(4096,SIZES[name]-i)
                    rows = list(islice(gen,count))
                    if len(rows)!=count:
                        raise ValueError(f"Too few {name} rows at {i}")
                    docs,qs,tasks,labels = map(list,zip(*rows))
                    x = np.empty((count,WIDTH+2),dtype="<u2")
                    x[:,:WIDTH] = encode(tok,docs,qs)
                    x[:,WIDTH] = tasks
                    x[:,WIDTH+1] = labels
                    seen.update(sha256(row).digest()[:16] for row in x)
                    pos += sum(labels)
                    digest.update(x)
                    f.write(x.tobytes())
                report["additional"][name] = dict(new=len(seen)-prior,positive=pos)
                print(name,report["additional"][name],flush=True)
        report.update(unique=len(seen),sha256=digest.hexdigest(),
                      actions_sha256=sha256((ROOT/"actions.jsonl").read_bytes()).hexdigest())
        archive.write(ROOT/"actions.jsonl","actions.jsonl")
        archive.writestr("extra.json",json.dumps(report))
    (ROOT/"extra.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    pack()
