"""Build a separate corpus from source, never reading v8 packed arrays or predictions."""
from functools import lru_cache
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from random import Random
import re
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from experiments.ray8_data import WIDTH, encode, facts, verification, replay, snli

ROOT = Path("runs/ray81")
SIZES = dict(snli=500000,ranking=1400000,qa=500000,answers=400000,choice=300000,
             verification=500000,facts=350000,causal=450000,logic=400000,replay=100000,boolq=100000)
N = 5000000


def bool_split():
    with ZipFile("runs/prism10/boolq.zip") as z:
        rows = [json.loads(x) for x in z.read("BoolQ/train.jsonl").splitlines()]
    Random(81).shuffle(rows)
    reserved = {r["passage"] for r in rows[:800]}
    return [r for r in rows[800:] if r["passage"] not in reserved],rows[:800]


def questions(rows,rng):
    while True:
        rng.shuffle(rows)
        for r in rows:
            yield r["passage"],r["question"]+"?",0,int(r["label"])


@lru_cache(maxsize=40000)
def terms(text):
    return set(re.findall(r"[a-z0-9]+",text.lower())) - set("how why when what which who was were are from the and for with that".split())


def squad_groups():
    articles = json.loads((ROOT/"squad.json").read_text())["data"]
    groups,impossible = [],[]
    for article in articles:
        paras = article["paragraphs"]
        docs = [p["context"] for p in paras]
        bags = [terms(d) for d in docs]
        for p in paras:
            for r in p["qas"]:
                query = r["question"]
                if r["is_impossible"]:
                    impossible.append((p["context"],query))
                    continue
                answer = r["answers"][0]["text"].strip()
                if not answer:
                    continue
                q = terms(query)
                candidates = [i for i,d in enumerate(docs) if d!=p["context"] and answer.lower() not in d.lower()]
                candidates.sort(key=lambda i:len(bags[i]&q)/(1+len(bags[i]))**.25,reverse=True)
                if len(candidates)>=3:
                    groups.append((p["context"],query,answer,[docs[i] for i in candidates[:8]]))
    return groups,impossible


def natural(kind,groups,impossible,rng):
    epoch = 0
    while True:
        rng.shuffle(groups)
        for doc,q,a,neg in groups:
            if kind=="ranking":
                prompt = ("Is this relevant to the claim: ","","Is this passage relevant? ",
                          "Find evidence for: ","Which passage answers: ")[epoch%5]+q
                yield doc,prompt,1,1
                for d in [neg[0],*rng.sample(neg[1:],2)]:
                    yield d,prompt,1,0
            elif kind=="qa":
                prefix = ("Does this passage answer: ","Is there enough information to answer: ",
                          "Is the answer given here? ","Can you answer this from the text? ")[epoch%4]
                yield doc,prefix+q,0,1
                other,query = rng.choice(impossible) if rng.random()<.5 else (rng.choice(neg),q)
                yield other,prefix+query,0,0
            else:
                wrong = rng.choice(groups)[2]
                if wrong.lower() in doc.lower():
                    continue
                # Put the candidate first when a long question would erase it.
                for answer,y in ((a,1),(wrong,0)):
                    text = f"Candidate: {answer}. {q}" if len(q)>85 or epoch%2 else f"{q} Candidate: {answer}"
                    yield doc,text,2,y
        epoch += 1


EVENTS = [
    ("the pipe burst","the floor got wet"),("the fuse blew","the lights went out"),
    ("the battery died","the phone shut down"),("the road flooded","the bus was diverted"),
    ("the sensor detected smoke","the alarm sounded"),("the lock jammed","the door stayed closed"),
    ("the server crashed","the website went offline"),("the temperature dropped","the pond froze"),
    ("the train was delayed","the passenger missed a connection"),("the tank ran dry","the pump stopped"),
    ("the wind picked up","the kite rose"),("the payment failed","the order was cancelled"),
    ("the key broke","the safe stayed locked"),("the fan stopped","the engine overheated"),
    ("the sun came out","the snow melted"),("the deadline passed","the application was rejected")]


def reasoning(rng,causal):
    names = "Alex Drew Yan Erin Mia Sam Jesse Kit Jun Lee Tony Jo Kam Sky".split()
    while True:
        a,b,c,d = rng.sample(names,4)
        if causal:
            (x,y),(z,w),(v,u) = rng.sample(EVENTS,3)
            pieces = [f"At {a}'s site, {x}, so {y}.",f"At {b}'s site, {w} because {z}.",
                      f"At {c}'s site, {v} caused this outcome: {u}."]
            rng.shuffle(pieces)
            cause = rng.choice([True,False])
            event = y if cause else x
            target,other = (x,z) if cause else (y,w)
            q = "Which is the more likely "+("cause" if cause else "effect")+"?"
            for candidate,label in ((target,1),(other,0)):
                yield f"At {a}'s site, {event}. "+" ".join(pieces),q+" Candidate: "+candidate,2,label
        else:
            yes,no,other = rng.choices((True,False),k=3)
            facts_ = [f"{n} is {'in' if flag else 'out'}." for n,flag in ((a,yes),(b,no),(c,other))]
            rng.shuffle(facts_)
            mode = rng.randrange(4)
            condition,truth = [("both",yes and no),("either",yes or no),
                               ("exactly one",yes!=no),("neither",not(yes or no))][mode]
            state = " ".join(facts_)+f" {d} can enter if and only if "+[
                f"{a} and {b} are both in.",f"{a} or {b} or both are in.",
                f"exactly one of {a} and {b} is in.",f"neither {a} nor {b} is in."][mode]
            yield state,f"Can {d} enter?",0,int(truth)
            yield state,f"Is {d} barred from entering?",0,int(not truth)


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(".ettin")
    rng = Random(81)
    train,cal = bool_split()
    groups,impossible = squad_groups()
    print("SQuAD",len(groups),len(impossible),flush=True)
    streams = [snli(),*(natural(k,groups,impossible,rng) for k in ("ranking","qa","answers")),
               facts(rng,True),verification(rng),facts(rng,False),reasoning(rng,True),
               reasoning(rng,False),replay(),questions(train,rng)]
    report = dict(sizes=SIZES,train_boolq=len(train),calibration=len(cal),parts={})
    digest = sha256()
    seen = set()
    with ZipFile(ROOT/"data.zip","w",ZIP_DEFLATED,compresslevel=1) as archive:
        archive.writestr("cal.json",json.dumps(cal))
        with archive.open("train.bin","w",force_zip64=True) as f, (ROOT/"teacher.jsonl").open("w") as teacher:
            for (name,size),stream in zip(SIZES.items(),streams,strict=True):
                start = len(seen)
                pos = 0
                for i in range(0,size,2048):
                    rows = list(islice(stream,min(2048,size-i)))
                    assert len(rows)==min(2048,size-i)
                    docs,queries,heads,labels = map(list,zip(*rows))
                    block = np.empty((len(rows),WIDTH+2),dtype="<u2")
                    block[:,:WIDTH] = encode(tok,docs,queries)
                    block[:,WIDTH] = heads
                    block[:,WIDTH+1] = labels
                    if name=="snli":
                        for d,q,_,_ in rows:
                            teacher.write(json.dumps([d,q])+"\n")
                    if name=="ranking":
                        assert labels==[1,0,0,0]*(len(rows)//4)
                    pos += sum(labels)
                    seen.update(sha256(row).digest()[:16] for row in block)
                    digest.update(block)
                    f.write(block.tobytes())
                report["parts"][name] = dict(new=len(seen)-start,positive=pos)
                print(name,report["parts"][name],flush=True)
        assert sum(SIZES.values())==N
        report.update(unique=len(seen),sha256=digest.hexdigest())
        archive.write(ROOT/"teacher.jsonl","teacher.jsonl")
        archive.writestr("manifest.json",json.dumps(report))
    (ROOT/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
