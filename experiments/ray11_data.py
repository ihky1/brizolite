"""Public training rows only. Evaluation prompts never enter the archive."""
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

ROOT = Path('runs/ray11')


def pack():
    from transformers import AutoTokenizer
    from experiments.ray8_data import snli
    from experiments.ray_v101 import E5
    from itertools import islice
    tok = AutoTokenizer.from_pretrained('runs/ettin68',local_files_only=True)
    e5 = AutoTokenizer.from_pretrained(E5,local_files_only=True)
    teacher = json.loads(Path('checkpoints/ray-v10/teacher.json').read_text())
    with ZipFile('runs/ray10/data.zip') as archive:
        blob = archive.read('train.bin')
    assert sha256(blob).hexdigest()=='5ee269843e2dba444e9b0706934b5c2edcebdddad1d8c42f27877234994e88b9'
    a = np.frombuffer(blob,'<u2').reshape(-1,114)
    ids = list(map(int,teacher['soft']))
    assert len(ids)==8192 and min(ids)>=1040000 and max(ids)<1280000
    docs,qs,y = [],[],[]
    for k in ids:
        r = a[k,:112].tolist()
        i = r.index(tok.sep_token_id)
        docs.append(tok.decode(r[i+1:],skip_special_tokens=True))
        qs.append(tok.decode(r[1:i]))
        y.append(.55*a[k,-1]+.45*teacher['soft'][str(k)])
    for d,q,_,v in islice(snli(),210000,308304):
        docs.append(d)
        qs.append('Does the text imply this? '+q)
        y.append(float(v))
    with ZipFile(ROOT/'natural.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
        h = sha256()
        with z.open('natural.bin','w') as stream:
            for i in range(0,len(y),2048):
                tokens = e5(qs[i:i+2048],docs[i:i+2048],max_length=128,padding='max_length',
                            truncation=True,return_attention_mask=False).input_ids
                b = np.column_stack((tokens,y[i:i+2048])).astype('<f4').tobytes()
                stream.write(b)
                h.update(b)
        meta = dict(sha256=h.hexdigest(),rows=len(y),teacher=teacher['model'],revision=teacher['revision'],
                    snli=sha256(Path('runs/ray8/snli.parquet').read_bytes()).hexdigest())
        z.writestr('natural.json',json.dumps(meta))
        print(meta)


if __name__=='__main__':
    pack()
