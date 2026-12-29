"""Decode the locked v10 training archive, retaining group boundaries."""
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from transformers import AutoTokenizer

ROOT = Path('runs/ray103')
SLICES = [(0,640000,128000,1),(640000,1040000,160000,4),(1040000,1240000,120000,1),
          (1240000,1280000,40000,1),(1280000,1480000,32000,1),(1480000,1680000,32000,1),
          (1680000,1880000,32000,1),(1880000,2000000,96000,8)]


def selected():
    rng = np.random.default_rng(103)
    for lo,hi,n,g in SLICES:
        ids = rng.choice((hi-lo)//g,n//g,replace=False)
        yield (lo+ids[:,None]*g+np.arange(g)).flatten()


def pack():
    from experiments.ray_v101 import E5
    tok = AutoTokenizer.from_pretrained('runs/ettin68',local_files_only=True)
    e5 = AutoTokenizer.from_pretrained(E5,local_files_only=True)
    with ZipFile('runs/ray10/data.zip') as z:
        blob = z.read('train.bin')
        rules = z.read('rows.json')
    assert sha256(blob).hexdigest()=='5ee269843e2dba444e9b0706934b5c2edcebdddad1d8c42f27877234994e88b9'
    data = np.frombuffer(blob,'<u2').reshape(-1,114)
    h = sha256()
    with ZipFile(ROOT/'data.zip','w',ZIP_DEFLATED,compresslevel=1) as out:
        out.writestr('rows.json',rules)
        with out.open('examples.bin','w') as stream:
            for ids in selected():
                for i in range(0,len(ids),2048):
                    rows = data[ids[i:i+2048]]
                    texts = rows[:,:112].tolist()
                    pos = [r.index(tok.sep_token_id) for r in texts]
                    qs = tok.batch_decode([r[1:j] for r,j in zip(texts,pos)],skip_special_tokens=True)
                    docs = tok.batch_decode([r[j+1:] for r,j in zip(texts,pos)],skip_special_tokens=True)
                    x = e5(qs,docs,padding='max_length',max_length=128,truncation=True,return_attention_mask=False)
                    arr = np.column_stack((x.input_ids,rows[:,112:])).astype('<i4')
                    stream.write(arr.tobytes())
                    h.update(arr)
                print(len(ids),flush=True)
        out.writestr('manifest.json',json.dumps(dict(sha256=h.hexdigest(),slices=SLICES)))
    print(h.hexdigest())


if __name__=='__main__':
    pack()
