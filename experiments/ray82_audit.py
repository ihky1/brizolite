"""Look for exact encoded inputs across all ten million rows, ignoring head and label."""
from collections import Counter
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np
from transformers import AutoTokenizer

from experiments.ray81_audit import sources
from experiments.ray81_data import ROOT as PRIOR
from experiments.ray82_eval import CKPT, ROOT, WIDTH, encode, legacy, alchemy, SCONE
from experiments.ray82_data import OLD, SIZES


def inputs(archive):
    yield from sources(archive)
    for name,(pairs,_) in legacy():
        for d,q in pairs:
            yield name,d,q
    for pairs,_ in alchemy():
        for d,q in pairs:
            yield "alchemy",d,q


def action_audit(tok):
    def collisions(matrix):
        return sum(len(set(map(bytes,group)))!=len(group) for group in matrix)
    test = list(alchemy())
    with ZipFile(ROOT/"extra.zip") as archive, archive.open("extra.bin") as stream:
        width = (WIDTH+2)*2
        stream.seek((OLD-SIZES["actions"])*width)
        rows = np.frombuffer(stream.read(),dtype="<u2").reshape(-1,8,WIDTH+2)
        assert np.all(rows[:,:,-2]==3) and np.all(rows[:,:,-1]==[1,0,0,0,0,0,0,0])
        train_collisions = collisions(rows[:,:,:WIDTH])
    pairs = [p for pool,_ in test for p in pool]
    matrix = encode(tok,*map(list,zip(*pairs)))
    pools = np.split(matrix,np.cumsum([len(pool) for pool,_ in test])[:-1])
    return dict(train_collisions=train_collisions,test_collisions=collisions(pools),
                random_accuracy=float(np.mean([sum(y)/len(y) for _,y in test])),
                first_legal=float(np.mean([y[0] for _,y in test])),
                scone_sha256={k:sha256((SCONE/f"{k}.json").read_bytes()).hexdigest() for k in ("train","test")})


def main():
    tok = AutoTokenizer.from_pretrained(".ettin")
    with ZipFile(PRIOR/"data.zip") as old, ZipFile(ROOT/"extra.zip") as new:
        tasks,docs,qs = map(list,zip(*inputs(old)))
        keys = [sha256(row).digest() for row in encode(tok,docs,qs)]
        wanted = set(keys)
        report = dict(eval_pairs=Counter(tasks),checked=0,matches={})
        for z,path,meta in [(old,"train.bin","manifest.json"),(new,"extra.bin","extra.json")]:
            digest = sha256()
            found = set()
            with z.open(path) as stream:
                while block := stream.read(16384*(WIDTH+2)*2):
                    digest.update(block)
                    rows = np.frombuffer(block,dtype="<u2").reshape(-1,WIDTH+2)
                    report["checked"] += len(rows)
                    found.update(wanted.intersection(sha256(row).digest() for row in rows[:,:WIDTH]))
            assert digest.hexdigest()==json.loads(z.read(meta))["sha256"]
            report["matches"][path] = Counter(k for k,h in zip(tasks,keys) if h in found)
    assert report["checked"]==10000000
    report["actions"] = action_audit(tok)
    print(report)
    CKPT.mkdir(exist_ok=True)
    (CKPT/"audit.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
