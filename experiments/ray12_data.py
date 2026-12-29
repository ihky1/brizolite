"""Pack only tokens for public evaluation prompts. Keep gold labels local."""
from pathlib import Path
from hashlib import sha256
from random import Random
from itertools import islice
from zipfile import ZipFile,ZIP_DEFLATED
import json
import numpy as np

ROOT = Path('runs/ray12')
CKPT = Path('checkpoints/ray-v12')
BASE = ROOT/'base'
REV = 'c1899de289a04d12100db370d81485cdf75e47ca'
WEIGHTS = 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
LIMIT = 192


def encode(tok,pairs):
    pre,post = tok.apply_chat_template([dict(role='user',content='@@PAIR@@')],tokenize=False,
        add_generation_prompt=True,enable_thinking=False).split('@@PAIR@@')
    suffix = tok.encode(post,add_special_tokens=False)
    result = []
    for i in range(0,len(pairs),1024):
        rows = [pre+'Answer Yes or No only.\nQuestion: '+q+'\nContext: '+d for d,q in pairs[i:i+1024]]
        x = tok(rows,add_special_tokens=False,return_attention_mask=False).input_ids
        result.extend([v[:LIMIT-len(suffix)]+suffix for v in x])
    return result


def test_sets():
    from experiments.ray11_holdout import held
    from experiments.ray10_eval import DATA,validation,retrieval,alchemy
    rte,_ = validation('RTE')
    copa,_ = validation('COPA')
    b = list(map(json.loads,(DATA/'boolq.jsonl').read_text().splitlines()))
    pools,gold,counts = zip(*retrieval(DATA/'scifact.zip'))
    actions,choices = zip(*alchemy())
    pairs = dict(transfer=[p for _,group in held() for p in group],
        rte=[(r['premise'],'Does the text imply this? '+r['hypothesis']) for r in rte],
        copa=[(r['premise'],r['question']+': '+r[k]) for r in copa for k in ('choice1','choice2')],
        boolq=[(r['passage'],r['question']+'?') for r in b],
        scifact=[p for group in pools for p in group],alchemy=[p for group in actions for p in group])
    labels = dict(rte=[r['label']=='entailment' for r in rte],copa=[r['label'] for r in copa],
                  boolq=[r['label'] for r in b],scifact=(gold,counts),alchemy=choices)
    return pairs,labels


def training():
    from experiments.ray111_data import generate
    from experiments.ray81_data import bool_split
    from experiments.ray8_data import snli
    rows = [(d,q,y) for g in generate(1536) for (d,q),y in zip(g,(1,0,0,1))]
    rows.extend((d,'Does the text imply this? '+q,y) for d,q,_,y in islice(snli(),310000,314096))
    rows.extend((r['passage'],r['question']+'?',int(r['label'])) for r in Random(17).sample(bool_split()[0],2048))
    return rows


def pack():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    train = training()
    tests,_ = test_sets()
    seen = {(d,q) for d,q,y in train}
    assert len(train)==12288 and seen.isdisjoint(p for vv in tests.values() for p in vv)
    manifest = {}
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
        for name,pairs in dict(train=[(d,q) for d,q,_ in train],**tests).items():
            ids = encode(tok,pairs)
            arr = np.full((len(ids),LIMIT),-1,dtype='<i4')
            for j,row in enumerate(ids):
                arr[j,:len(row)] = row
            manifest[name] = dict(rows=len(ids),tokens=sum(map(len,ids)),at_limit=sum(len(x)==LIMIT for x in ids),
                digest=sha256(json.dumps(pairs).encode()).hexdigest(),tokens_sha256=sha256(arr).hexdigest())
            print(name,manifest[name],flush=True)
            z.writestr(name+'.bin',arr.tobytes())
        z.writestr('labels.bin',bytes(y for _,_,y in train))
        z.writestr('manifest.json',json.dumps(manifest))
    (CKPT/'data.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    pack()
