"""Public training mix with reserved calibration contexts. Never send test labels."""
from experiments.ray153_data import ROOT,OUT,read,sha256,json,Random,Counter,BASE,pq,reorder
from experiments.ray153_scenes import training,probe
from experiments.ray153_features import encode
from experiments.ray151_data import synthetic,probe as previous_probe
from experiments.ray151_transfer import build
from experiments.ray15_pack import corpus
from experiments.ray152_pack import group,ZipFile,ZIP_DEFLATED,np,direct,compatibility
from experiments.ray96_stream import ROOT as CACHE


def test_rows():
    return sum([read(f'runs/ray{i}/external.json') for i in [153,152,15,145,144,143,142,141]],[])+list(previous_probe())+list(probe())


def extra(rng):
    for src in read('docs/RAY_TRAIN.json'):
        k = src['repo']
        if k not in ('zeroshot/twitter-financial-news-sentiment','mteb/amazon_counterfactual'):
            continue
        for f in src['files']:
            path = CACHE/f['local']
            assert sha256(path.read_bytes()).hexdigest()==f['sha256']
            for row in pq.read_table(path).to_pylist():
                if k.startswith('mteb'):
                    q = 'Is this statement counterfactual?'
                    opts = ['No','Yes']
                else:
                    q = 'Which outlook best describes this market news?'
                    opts = ['Bearish','Bullish','Neutral']
                yield k,*reorder(rng,row['text'],q,opts,row['label'])


def split():
    test = test_rows()
    exclude = {(d or q).strip().casefold() for t,d,q,o,y in test+build()}
    groups = corpus(exclude.copy())
    rng = Random(153)
    for k,d,q,o,y in extra(rng):
        groups[k].append((d,q,o,y))
    parts = [[],[]]
    used = set()
    for name,pool in groups.items():
        rng.shuffle(pool)
        count = 0
        for d,q,o,y in pool:
            if len(d)+len(q)+sum(map(len,o))>570 or (d or q).strip().casefold() in exclude:
                continue
            key = (d.strip().casefold(),q.strip().casefold(),tuple(sorted(o)))
            if key in used:
                continue
            used.add(key)
            parts[int(group(d,q)==9)].append((name,d,q,o,y))
            count+=1
            if count>=2200:
                break
    for r in list(training())+list(synthetic(3072)):
        t,d,q,o,y = r
        key = (d.strip().casefold(),q.strip().casefold(),tuple(sorted(o)))
        if key in used or d.casefold() in exclude:
            continue
        used.add(key)
        parts[int(group(d,q)==9)].append(r)
    for part in parts:
        rng.shuffle(part)
    return [*parts,test]


def pack():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    pre,post = tok.apply_chat_template([dict(role='user',content='@@TEXT@@')],tokenize=False,
            add_generation_prompt=True,enable_thinking=False).split('@@TEXT@@')
    parts = split()
    matrix = np.asarray(read('checkpoints/ray-v15.2/templates.json'))
    rows = sum(parts,[])
    info = dict(splits=list(map(len,parts)),labels=[r[-1] for r in sum(parts[:2],[])],
                widths=[len(r[3]) for r in rows],rules=[],lengths=[],direct=[],compat=[],rewrite=[])
    info['ids'] = [tok.encode(c,add_special_tokens=False)[0] for c in [*'ABCDEF','Yes','No']]
    prompts,checks,features = {},[],[]
    def idx(s):
        return prompts.setdefault(s,len(prompts))
    for _,d,q,o,y in rows:
        claims,k,c,x = encode(d,q,o,matrix)
        checks.extend(c)
        features.append(x)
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
    print('max length',max(info['lengths']),flush=True)
    assert max(info['lengths'])<=512
    raw = {'meta.json':json.dumps(info).encode(),'ids.bin':(ROOT/'ids.bin').read_bytes(),
           'checks.f32':np.array(checks,dtype='<f4').tobytes(),'features.f32':np.array(features,dtype='<f4').tobytes()}
    hashes = {k:sha256(v).hexdigest() for k,v in raw.items()}
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
        for k,v in raw.items():
            z.writestr(k,v)
        z.writestr('manifest.json',json.dumps(hashes))
    stats = dict(splits=info['splits'],counts=[Counter(r[0] for r in p) for p in parts[:2]],
        rules=Counter(info['rules']),sequences=len(prompts),tokens=sum(info['lengths']),hashes=hashes,
        test_sha256=sha256(json.dumps(parts[-1]).encode()).hexdigest())
    print(stats)
    (OUT/'data.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    pack()
