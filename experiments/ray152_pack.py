"""Pack candidate rewrites, never include test labels in Modal inputs."""
from experiments.ray152_data import ROOT,OUT,read,sha256,json,Random,Counter
from experiments.ray151_data import synthetic,probe
from experiments.ray152_format import proposal,parse,attributes
from experiments.ray15_format import direct,compatibility
from experiments.ray15_data import BASE,ZipFile,ZIP_DEFLATED,np


def group(d,q):
    return int(sha256((d or q).strip().casefold().encode()).hexdigest()[:8],16)%10


def split():
    with ZipFile('runs/ray15/tokens.zip') as archive:
        raw = archive.read('teach.json')
        assert sha256(raw).hexdigest()==read('checkpoints/ray-v15/data.json')['hashes']['teach.json']
        labels = json.loads(archive.read('meta.json'))['labels']
    public = [('public',d,q,o,y) for (d,q,o),y in zip(json.loads(raw),labels)]
    seen = [read(ROOT/'external.json')]+[read(f'runs/ray{i}/external.json') for i in (15,145,144,143,142,141)]
    test = sum(seen,[])+list(probe())
    exclude = {(d or q).strip().casefold() for t,d,q,o,y in test}
    parts = [[],[],[]]
    for r in public+list(synthetic(8192)):
        t,d,q,o,y = r
        if (d or q).strip().casefold() in exclude:
            continue
        bucket = group(d,q)
        parts[0 if bucket<7 else 1 if bucket<9 else 2].append(r)
    for part in parts:
        Random(152).shuffle(part)
    return [*parts,test]


def pack():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    pre,post = tok.apply_chat_template([dict(role='user',content='@@TEXT@@')],tokenize=False,
            add_generation_prompt=True,enable_thinking=False).split('@@TEXT@@')
    parts = split()
    rows = sum(parts,[])
    info = dict(splits=list(map(len,parts)),labels=[r[-1] for r in sum(parts[:3],[])],
                widths=[len(r[3]) for r in rows],attrs=[],rules=[],lengths=[],direct=[],compat=[],rewrite=[])
    info['ids'] = [tok.encode(c,add_special_tokens=False)[0] for c in [*'ABCDEF','Yes','No']]
    prompts = {}
    def idx(s):
        return prompts.setdefault(s,len(prompts))
    for _,d,q,o,y in rows:
        info['attrs'].append(attributes(q))
        rule = next((k for k in range(1,6) if parse(q,k)),0)
        claims,k = proposal(d,q,o,rule)
        info['rules'].append(k)
        info['direct'].append(idx(direct(d,q,o)))
        info['compat'].extend(idx(compatibility(d,q,a)) for a in o)
        info['rewrite'].extend(idx(s) for s in claims)
    texts = list(prompts)
    with (ROOT/'ids.bin').open('wb') as f:
        for i in range(0,len(texts),2048):
            ids = tok([pre+s+post for s in texts[i:i+2048]],add_special_tokens=False,
                      return_attention_mask=False).input_ids
            info['lengths'].extend(map(len,ids))
            f.write(np.asarray([x for seq in ids for x in seq],dtype='<i4').tobytes())
    assert max(info['lengths'])<=320
    raw = {'meta.json':json.dumps(info).encode(),'ids.bin':(ROOT/'ids.bin').read_bytes()}
    hashes = {k:sha256(v).hexdigest() for k,v in raw.items()}
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
        for k,v in raw.items():
            z.writestr(k,v)
        z.writestr('manifest.json',json.dumps(hashes))
    stats = dict(splits=info['splits'],counts=[Counter(r[0] for r in p) for p in parts[:3]],
        rules=Counter(info['rules']),sequences=len(prompts),tokens=sum(info['lengths']),hashes=hashes,
        rows_sha256=sha256(json.dumps(rows).encode()).hexdigest())
    print(stats)
    (OUT/'data.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    pack()
