"""One million scored candidates. Match old prompts by retaining original length filter."""
from experiments.ray15_pack import corpus,split
from experiments.ray15_data import BASE,read,ZipFile,ZIP_DEFLATED,np,Counter
from experiments.ray15_format import compatibility,direct
from experiments.ray151_format import hypothesis
from experiments.ray151_data import ROOT,OUT,probe,synthetic,sha256,json,Random


def pack():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    pre,post = tok.apply_chat_template([dict(role='user',content='@@TEXT@@')],tokenize=False,
            add_generation_prompt=True,enable_thinking=False).split('@@TEXT@@')
    def enc(rows):
        return tok([pre+r+post for r in rows],add_special_tokens=False,return_attention_mask=False).input_ids
    cases = list(probe())
    prior = sum([read(f'runs/ray{i}/external.json') for i in (15,145,144,143,142,141)],[])
    pool,cal = split(corpus({(d or q).strip().casefold() for t,d,q,opts,y in prior+cases}))
    def select(pool,n):
        out = []
        for i in range(0,len(pool),1024):
            chunk = pool[i:i+1024]
            full = enc([direct(d,q,o) for _,d,q,o,y in chunk])
            singles = iter(enc([compatibility(d,q,a) for _,d,q,o,y in chunk for a in o]))
            for row,seq in zip(chunk,full):
                other = [next(singles) for _ in row[3]]
                if max(map(len,[seq]+other))<=192:
                    out.append(row)
                    if len(out)==n:
                        return out
        raise ValueError(n)
    natural = select(pool,200000)
    valid = select(cal,4096)
    n = sum(len(r[3]) for r in natural)
    assert n==599672
    syn = list(synthetic((1000000-n)//2))
    print('selected',n,len(syn),flush=True)
    train = natural+syn
    Random(17).shuffle(train)
    rows = train+valid+prior+cases
    lengths = []
    with (ROOT/'hyp.bin').open('xb') as f:
        for i in range(0,len(rows),1024):
            ids = enc([hypothesis(d,q,a) for _,d,q,o,y in rows[i:i+1024] for a in o])
            lengths.extend(map(len,ids))
            f.write(np.asarray([x for seq in ids for x in seq],dtype='<i4').tobytes())
            if i%51200==0:
                print(i,len(lengths),max(lengths),flush=True)
    assert max(lengths)<=320
    info = dict(lengths=lengths,widths=[len(r[3]) for r in rows],labels=[r[-1] for r in train+valid],
        splits=list(map(len,[train,valid,prior,cases])),ids=[tok.encode(x,add_special_tokens=False)[0] for x in [*'ABCDEF','Yes','No']])
    seed = [[d,q,o[y],o[1-y]] for _,d,q,o,y in syn[:1024]]
    raw = {'meta.json':json.dumps(info).encode(),'seed.json':json.dumps(seed).encode()}
    for key,texts in [('direct',[direct(d,q,o) for _,d,q,o,y in cases]),
                      ('compat',[compatibility(d,q,a) for _,d,q,o,y in cases for a in o])]:
        raw[key+'.json'] = json.dumps(enc(texts)).encode()
    hashes = {k:sha256(v).hexdigest() for k,v in raw.items()}
    hashes['hyp.bin'] = sha256((ROOT/'hyp.bin').read_bytes()).hexdigest()
    with ZipFile('runs/ray151/hypotheses.zip','x',ZIP_DEFLATED,compresslevel=1) as z:
        z.write(ROOT/'hyp.bin','hyp.bin')
        for k,v in raw.items():
            z.writestr(k,v)
        z.writestr('manifest.json',json.dumps(hashes))
    audit = dict(splits=info['splits'],natural=n,synthetic=1000000-n,decisions=Counter(r[0] for r in train),
        probe=sha256(json.dumps(cases).encode()).hexdigest(),hashes=hashes)
    with (OUT/'data.json').open('x') as f:
        json.dump(audit,f,indent=2)


if __name__=='__main__':
    pack()
