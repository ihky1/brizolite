"""Pack exactly three million binary decisions. Only official training partitions."""
from hashlib import sha256
from itertools import islice, cycle
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

import numpy as np

ROOT = Path("runs/ray8")
WIDTH = 112
TASKS = ("classification","ranking","choice","verification")
SIZES = dict(snli=500000,marco=1000000,choice=500000,verification=500000,
             facts=350000,replay=50000,boolq=100000)


def records(path):
    import pyarrow.parquet as pq
    for part in pq.ParquetFile(path).iter_batches(batch_size=2048):
        yield from part.to_pylist()


def snli():
    for r in records(ROOT/"snli.parquet"):
        if r["label"]>=0:
            yield r["premise"],r["hypothesis"],0,int(r["label"]==0)


def marco(rng):
    # All available judged passages, followed by mismatched negatives and positive replay.
    positives = []
    for r in records(ROOT/"marco.parquet"):
        passages = r["passages"]
        for p,y in zip(passages["passage_text"],passages["is_selected"],strict=True):
            if p.strip() and r["query"].strip() and y in (0,1):
                if y:
                    positives.append((r["query"],p))
                yield p,r["query"],1,y
    rng.shuffle(positives)
    for i,(q,p) in enumerate(cycle(positives)):
        yield p,q,1,1
        other = positives[(i+1)%len(positives)]
        if q!=other[0]:
            yield other[1],q,1,0


def facts(rng,choice):
    names = "Ada Max Oscar Joy Ella Sam Henry Ivan Jack Kyle Dawn Bob".split()
    attributes = "green red yellow blue purple black white orange".split()
    while True:
        people = rng.sample(names,4)
        values = rng.sample(attributes,4)
        doc = ". ".join(f"{p} has a {v} token" for p,v in zip(people,values))+"."
        i = rng.randrange(4)
        yes = rng.randrange(2)
        value = values[i if yes else (i+rng.randrange(1,4))%4]
        if choice:
            yield doc,f"Which token does {people[i]} have? Candidate: {value}",2,yes
        else:
            neg = rng.randrange(2)
            query = f"Does {people[i]} {'not ' if neg else ''}have a {value} token?"
            yield doc,query,0,yes^neg


def action_text(state,action):
    op,i,j = action
    return " ".join(f"{k+1}:{s or '_'}" for k,s in enumerate(state)),f"Action {op} from {i+1} to {j+1}"


def verification(rng):
    from experiments.prism09_demo import legal
    from experiments.prism08_data import ORD
    while True:
        state = ["".join(rng.choices("rygop",k=rng.randint(0,4))) for _ in ORD]
        pool = list(legal(state))
        if len(pool)<2:
            continue
        ((op,i,j),_), (other,_) = rng.sample(pool,2)
        if op<2:
            text = f"Pour the {ORD[i]} beaker into the {ORD[j]} beaker."
        elif op==13:
            text = f"Mix the {ORD[i]} beaker."
        else:
            n = {6:1,7:2,11:3,12:4}[op]
            text = f"Remove {n} units from the {ORD[i]} beaker."
        for act,y in [([op,i,j],1),(other,0)]:
            doc,candidate = action_text(state,act)
            yield doc,text+" "+candidate,3,y


def replay():
    from brizolite.transfer66 import examples as transfer
    from brizolite.language65 import examples
    for r in cycle([*examples(),*transfer()]):
        yield r["state"],r["questions"]["logic"]["instructions"],0,int(r["gold"]["logic"]=="true")


def boolq(rng):
    with ZipFile("runs/prism10/boolq.zip") as z:
        rows = [json.loads(x) for x in z.read("BoolQ/train.jsonl").splitlines()]
    while True:
        rng.shuffle(rows)
        for r in rows:
            yield r["passage"],r["question"]+"?",0,int(r["label"])


def encode(tok,docs,queries):
    def ids(texts,n):
        return tok(texts,truncation=True,max_length=n,add_special_tokens=False,
                   return_attention_mask=False)["input_ids"]
    out = np.full((len(docs),WIDTH),tok.pad_token_id,dtype=np.uint16)
    for i,(d,q) in enumerate(zip(ids(docs,72),ids(queries,37),strict=True)):
        tokens = [tok.cls_token_id]+q+[tok.sep_token_id]+d+[tok.sep_token_id]
        out[i,:len(tokens)] = tokens
    return out


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(".ettin")
    rng = Random(817)
    streams = [snli(),marco(rng),facts(rng,True),verification(rng),facts(rng,False),replay(),boolq(rng)]
    total = sum(SIZES.values())
    packed = np.lib.format.open_memmap(ROOT/"train.npy",mode="w+",dtype=np.uint16,shape=(total,WIDTH+2))
    seen = set()
    offset = 0
    report = {}
    with (ROOT/"teacher.jsonl").open("w") as teacher:
        for (name,size),stream in zip(SIZES.items(),streams,strict=True):
            pos = 0
            start = offset
            for i in range(0,size,2048):
                rows = list(islice(stream,min(2048,size-i)))
                docs,queries,heads,labels = map(list,zip(*rows))
                end = offset+len(rows)
                block = packed[offset:end]
                block[:,:WIDTH] = encode(tok,docs,queries)
                block[:,WIDTH] = heads
                block[:,WIDTH+1] = labels
                pos += sum(labels)
                if name=="snli":
                    for d,q,_,_ in rows[:max(0,50000-i)]:
                        teacher.write(json.dumps([d,q])+"\n")
                seen.update(sha256(row).digest()[:16] for row in block)
                offset = end
            assert offset-start==size
            report[name] = dict(size=size,positive=pos,distinct_total=len(seen))
            print(name,report[name],flush=True)
    packed.flush()
    assert total==offset==3000000
    report["sha256"] = sha256(packed).hexdigest()
    (ROOT/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
