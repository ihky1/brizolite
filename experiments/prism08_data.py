"""Build the local Language Grounding corpus. Upstream files stay in ignored runs/."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random
import re
import struct
import zlib

ROOT = Path("runs/prism08")
SCONE = "333cb2df91aa34ee527abc185198da3292406fe4"
ORD = "first second third fourth fifth sixth seventh".split()
COLORS = dict(r="red",y="yellow",g="green",o="orange",p="purple",b="brown")
# 0-10 keep the v0.7 label order.
MIX, ABSTAIN, LOCATE = 13,14,15
COMMON = (0,1,6,7)
PRONOUN = re.compile(r"\b(it|them|they|there|its|those|these|this|that|same)\b",re.I)


def volumes(env):
    return [v.split(":")[1].strip("_") for v in env.split()]


def event(before,after):
    changes = [i for i in range(7) if before[i]!=after[i]]
    if len(changes)==1:
        a, = changes
        n = len(before[a])-len(after[a])
        return [MIX if not n else {1:6,2:7,3:11,4:12}[n],a,a]
    a,b = sorted(changes,key=lambda i:len(after[i])-len(before[i]))
    n = len(before[a])-len(after[a])
    assert n in (1,2) and len(after[b])-len(before[b])==n
    return [n-1,a,b]


def inventory(state):
    return [f"{ORD[i]} {len(s)} "+(" ".join(COLORS[c] for c in dict.fromkeys(s)) or "empty")
            for i,s in enumerate(state)]


def history(instruction,action):
    _,a,b = action
    roles = ORD[a] if a==b else ORD[a]+" to "+ORD[b]
    return f"{instruction} (affected {roles})"


def alchemy(split):
    for scene in json.loads((ROOT/f"{split}.json").read_text()):
        before = volumes(scene["initial_env"])
        past = ""
        for t,u in enumerate(scene["utterances"]):
            text = u["instruction"].strip()
            after = volumes(u["after_env"])
            label = event(before,after)
            yield dict(kind="alchemy",id=scene["identifier"],t=t,text=text,past=past,
                       objects=inventory(before),label=label,pronoun=bool(PRONOUN.search(text)))
            past = history(text,label)
            before = after


def archive(split):
    """Stream just one member, verify its ZIP CRC and parse the examples array."""
    name,n,crc = (("p2",88287102,1212364544) if split=="train" else ("p2test",668760,4159923728))
    with (ROOT/f"{name}.bin").open("rb") as f:
        header = f.read(30)
        assert header[:4]==b"PK\x03\x04"
        f.read(sum(struct.unpack("<HH",header[-4:])))
        stream = zlib.decompressobj(-15)
        buf = ""
        checksum = 0
        started = finished = False
        decoder = json.JSONDecoder()
        while n:
            block = f.read(min(n,32768))
            if not block:
                raise ValueError("Incomplete download")
            n -= len(block)
            payload = stream.decompress(block)
            checksum = zlib.crc32(payload,checksum)
            if finished:
                continue
            buf += payload.decode("ascii")
            if not started:
                buf = buf.split('"'+split+'": [',1)[1]
                started = True
            pos = 0
            while pos<len(buf):
                m = re.compile(r"[\s,]*").match(buf,pos)
                pos = m.end()
                if pos==len(buf):
                    break
                if buf[pos]=="]":
                    finished = True
                    break
                try:
                    row,pos = decoder.raw_decode(buf,pos)
                except json.JSONDecodeError:
                    break
                yield row
            buf = buf[pos:]
            if len(buf)>1000000:
                raise ValueError("Malformed ReaSCAN entry")
        if not (finished and stream.eof and checksum==crc):
            raise ValueError("ReaSCAN archive integrity failure")


def descriptor(item):
    pos,obj = item["position"],item["object"]
    return " ".join((obj["color"],obj["shape"],obj["size"],pos["row"],pos["column"]))


def reascan(split,exclude):
    rng = Random("ReaSCAN-P2-"+split)
    seen = set(exclude)
    for r in archive(split):
        scene = r["situation"]
        items = [descriptor(item) for item in scene["placed_objects"].values()]
        if not 2<=len(items)<=16 or len(items)!=len(set(items)):
            continue
        target = descriptor(scene["target_object"])
        text = r["command"].replace(","," ")
        key = hashlib.sha256(repr((text,sorted(items))).encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        rng.shuffle(items)
        i = items.index(target)
        yield dict(kind="rea",id=key,text=text,past="",objects=items,label=[LOCATE,i,i])


def contrasts(test):
    """Matched states, balanced contextual and underdetermined requests."""
    rng = Random(82 if test else 81)
    phrases = (["remove one unit from it","take one out of that one"] if test
               else ["drain one unit from it","throw out one from that beaker","remove one from it"])
    for i in range(128 if test else 1024):
        a,b = rng.sample(range(7),2)
        state = [rng.choice(["gg","yy","pp",""]) for _ in range(7)]
        state[a]=state[b]="rr"
        text = rng.choice(phrases)
        group = dict(kind="context",id=f"{test}-{i}",objects=inventory(state))
        for j in (a,b):
            yield dict(**group,text=text,past=history(f"drain the {ORD[j]} beaker by one",[6,j,j]),label=[6,j,j])
        yield dict(**group,text=text,past="",label=[ABSTAIN,-100,-100])
        yield dict(**group,text="take one from the red one" if test else "remove one from the red beaker",
                   past="",label=[ABSTAIN,-100,-100])
        state[b]="yy"
        yield dict(kind="unique",id=f"{test}-{i}",objects=inventory(state),
                   text="take one from the red one" if test else "remove one from the red beaker",
                   past="",label=[6,a,a])


def main():
    test = list(reascan("test",[]))
    rng = Random(17)
    train = []
    for i,row in enumerate(reascan("train",[r["id"] for r in test])):
        if i<6000:
            train.append(row)
        else:
            j = rng.randrange(i+1)
            if j<len(train):
                train[j]=row
    print("P2 eligible train",i+1,"sample",len(train),"test",len(test))
    data = {"train":list(alchemy("train"))+train+list(contrasts(False)),
            "dev":list(alchemy("dev")),
            "test":list(alchemy("test"))+test+list(contrasts(True))}
    for key,rows in data.items():
        print(key,Counter(r["kind"] for r in rows))
    blob = json.dumps(data,separators=(",",":")).encode()
    (ROOT/"ground.json").write_bytes(blob)
    print("sha256",hashlib.sha256(blob).hexdigest())


if __name__=="__main__":
    main()
