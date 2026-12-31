"""One fixed training and calibration split, independent of model size."""
from experiments.ray153_pack import test_rows
from experiments.ray152_pack import group, ZipFile, ZIP_DEFLATED, np, direct
from experiments.ray15_data import BASE, read, sha256, json
from pathlib import Path
from random import Random

ROOT = Path('runs/ray16')
OUT = Path('checkpoints/ray-v16')


def split(test):
    with ZipFile('runs/ray15/tokens.zip') as archive:
        hashes = read('checkpoints/ray-v15/data.json')['hashes']
        def checked(key):
            raw = archive.read(key)
            assert sha256(raw).hexdigest() == hashes[key]
            return json.loads(raw)
        public = checked('teach.json')
        labels = checked('meta.json')['labels']
    exclude = {(d or q).strip().casefold() for t,d,q,o,y in test}
    train,cal = [],[]
    for (d,q,o),y in zip(public,labels):
        if (d or q).strip().casefold() not in exclude:
            (train if group(d,q)<8 else cal).append(('public',d,q,o,y))
    for part in (train,cal):
        Random(17).shuffle(part)
    assert len(train)>=8192 and len(cal)>=1024
    return train[:8192],cal[:1024]


def pack():
    from transformers import AutoTokenizer
    ROOT.mkdir(exist_ok=True,parents=True)
    test = test_rows()
    train,cal = split(test)
    rows = train+cal+test
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    pre,post = tok.apply_chat_template([dict(role='user',content='@@TEXT@@')],tokenize=False,
            add_generation_prompt=True,enable_thinking=False).split('@@TEXT@@')
    ids = tok([pre+direct(d,q,o)+post for t,d,q,o,y in rows],add_special_tokens=False,
              return_attention_mask=False).input_ids
    info = dict(splits=list(map(len,[train,cal,test])),lengths=list(map(len,ids)),
                widths=[len(r[3]) for r in rows],labels=[r[-1] for r in train+cal],
                ids=[tok.encode(c,add_special_tokens=False)[0] for c in 'ABCDEF'])
    assert all(0<=r[-1]<len(r[3])<=6 for r in rows)
    raw = {'meta.json':json.dumps(info).encode(),
           'direct.bin':np.asarray([i for seq in ids for i in seq],dtype='<i4').tobytes()}
    audit = dict(splits=info['splits'],maximum=max(info['lengths']),train_tokens=sum(info['lengths'][:len(train)]),
                 hashes={k:sha256(v).hexdigest() for k,v in raw.items()},
                 test_sha256=sha256(json.dumps(test).encode()).hexdigest())
    print(audit)
    (OUT/'data.json').write_text(json.dumps(audit,indent=2))
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED) as z:
        for name,value in raw.items():
            z.writestr(name,value)


if __name__=='__main__':
    pack()
