"""Token-only training pack. Test inputs inherited verbatim from Nova-12."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json
from itertools import islice
from random import Random
import numpy as np
from experiments.ray12_data import BASE,LIMIT,ROOT as PREV,encode,test_sets,training

ROOT = Path('runs/ray121')
CKPT = Path('checkpoints/ray-v12.1')


def rows():
    from experiments.ray111_data import generate
    from experiments.ray8_data import snli
    from experiments.ray81_data import bool_split
    prev = training()
    synth = [(d,q,y) for g in generate(3072) for (d,q),y in zip(g,(1,0,0,1),strict=True)]
    assert synth[:6144]==prev[:6144]
    natural = prev[6144:]+[(d,'Does the text imply this? '+q,y) for d,q,_,y in islice(snli(),314096,318192)]
    seen = {(d,q) for d,q,_ in natural}
    rest = [(r['passage'],r['question']+'?',int(r['label'])) for r in bool_split()[0]
            if (r['passage'],r['question']+'?') not in seen]
    natural += Random(121).sample(rest,2048)
    return synth+natural


def pack():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    data = rows()
    tests,_ = test_sets()
    assert len(data)==24576
    pairs = [(d,q) for d,q,_ in data]
    assert set(pairs).isdisjoint(p for vv in tests.values() for p in vv)
    tokens = encode(tok,pairs)
    arr = np.full((len(tokens),LIMIT),-1,dtype='<i4')
    for i,r in enumerate(tokens):
        arr[i,:len(r)] = r
    with ZipFile(PREV/'tokens.zip') as old,ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED) as z:
        meta = json.loads(old.read('manifest.json'))
        for name in tests:
            assert sha256(json.dumps(tests[name]).encode()).hexdigest()==meta[name]['digest']
            z.writestr(name+'.bin',old.read(name+'.bin'))
        labels = bytes(y for d,q,y in data)
        meta['train'] = dict(rows=len(data),distinct=len(set(pairs)),digest=sha256(json.dumps(data).encode()).hexdigest(),
            tokens_sha256=sha256(arr).hexdigest(),labels_sha256=sha256(labels).hexdigest(),at_limit=sum(len(t)==LIMIT for t in tokens))
        z.writestr('labels.bin',labels)
        z.writestr('train.bin',arr.tobytes())
        z.writestr('manifest.json',json.dumps(meta))
        # Same user turn. Only the assistant thinking prefill changes.
        thinking = [tok.apply_chat_template([dict(role='user',content='Answer Yes or No only.\nQuestion: '+q+'\nContext: '+d)],
            add_generation_prompt=True,enable_thinking=True) for d,q in tests['transfer']]
        z.writestr('thinking.json',json.dumps(thinking))
    (CKPT/'data.json').write_text(json.dumps(meta,indent=2))
    print(meta['train'])


if __name__=='__main__':
    pack()
