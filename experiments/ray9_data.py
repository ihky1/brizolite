"""One query over four named scalar properties."""
from random import Random
from pathlib import Path
import re
import numpy as np
from experiments.ray84_data import train_groups

ROOT = Path("runs/ray9")


def parse(doc):
    if not doc.startswith("Scores: "):
        raise ValueError("Expected Scores: name number, ...")
    fields = [re.fullmatch(r"([A-Za-z]+) ([0-9]{1,3})",p) for p in doc[8:].split(", ")]
    if len(fields)!=4 or not all(fields):
        raise ValueError("Expected four named scores")
    names = [m[1] for m in fields]
    vals = [int(m[2]) for m in fields]
    if len(set(names))!=4 or len(set(vals))!=4:
        raise ValueError("Names and scores must be distinct")
    return names,vals


def training():
    gen = train_groups(Random(90))
    for _ in range(48000):
        group = next(gen)
        doc = group[0][0]
        names,_ = parse(doc)
        for block in (group[:4],group[4:]):
            labels = {q.split()[1]:y for _,q,_,y in block}
            yield doc,block[0][1].split(" ",2)[2][:-1],[labels[n] for n in names]


def pack(tok,rows,arm):
    texts,nums,labels = [],[],[]
    for doc,rule,y in rows:
        names,vs = parse(doc)
        nums.append(vs)
        labels.append(y)
        if arm=="joint":
            texts.extend(f"Did {name} {rule}? {doc}" for name in names)
        elif arm=="executor":
            texts.extend([rule,*[f"Score: {v}" for v in vs]])
        else:
            raise ValueError(arm)
    ids = tok(texts,padding=True,return_tensors="np").input_ids
    return ids.reshape(len(rows),-1,ids.shape[1]),np.array(nums),np.array(labels)


def main():
    from transformers import AutoTokenizer
    from hashlib import sha256
    import json
    from zipfile import ZipFile,ZIP_DEFLATED
    ROOT.mkdir(exist_ok=True,parents=True)
    tok = AutoTokenizer.from_pretrained(".ettin")
    rows = list(training())
    with ZipFile(ROOT/"data.zip","w",ZIP_DEFLATED,compresslevel=1) as z:
        for arm in ("joint","executor"):
            batches = [pack(tok,rows[i:i+2000],arm) for i in range(0,len(rows),2000)]
            width = max(x.shape[-1] for x,_,_ in batches)
            ids = np.vstack([np.pad(x,((0,0),(0,0),(0,width-x.shape[-1])),constant_values=tok.pad_token_id)
                             for x,_,_ in batches])
            blob = ids.astype("<u2").tobytes()
            z.writestr(arm+".bin",blob)
            print(arm,ids.shape,sha256(blob).hexdigest())
        z.writestr("rows.json",json.dumps(rows))


if __name__=="__main__":
    main()
