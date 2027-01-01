"""Fresh tasks, matched teacher gate, disjoint adaptation and test inputs."""
from experiments.ray161_data import (BASE,read,sha256,np,json,Random,normalize,ZipFile,
    ZIP_DEFLATED,pq,reorder,direct,test_rows)
from experiments.ray162_sources import ROOT,OUT
import importlib.util
import sys

FRESH = ['logical_fallacies','high_school_geography','business_ethics','conceptual_physics',
         'prehistory','marketing','swag','rte']
TRAIN = ['science','grammar','sentiment','duplicates']


def convert(k,r):
    if k=='science':
        return r['question'],'Which answer is correct?',[r['correct_answer']]+[r['distractor'+str(i)] for i in range(1,4)],0
    if k=='grammar':
        return r['sentence'],'Is this sentence grammatically acceptable?',['No','Yes'],r['label']
    if k=='sentiment':
        return r['sentence'],'What sentiment does this review express?',['Negative','Positive'],r['label']
    if k=='duplicates':
        return r['question1']+'\n'+r['question2'],'Do these questions ask the same thing?',['No','Yes'],r['label']
    if k=='rte':
        return r['sentence1'],'Does the text entail the claim "'+r['sentence2']+'"?',['Yes','No'],r['label']
    if k=='swag':
        return r['startphrase'],'Which ending best continues this situation?',[r[f'ending{i}'] for i in range(4)],r['label']
    return r['question'],'Which answer best addresses the question?',r['choices'],r['answer']


def collect(tok):
    rng = Random(162)
    prior = read('runs/ray161/external.json')+test_rows()
    seen = {normalize(d or q) for t,d,q,o,y in prior}
    fresh,gate,train,sources = [],[],[],{}
    for k in FRESH+TRAIN:
        path = ROOT/(k+'.parquet')
        sources[k] = dict(**read(ROOT/(k+'.source.json')),sha256=sha256(path.read_bytes()).hexdigest())
        pool = pq.read_table(path)
        indices = list(range(len(pool)))
        rng.shuffle(indices)
        rows = []
        for i in indices:
            d,q,o,y = convert(k,pool.slice(i,1).to_pylist()[0])
            if not d or not 0<=y<len(o) or not all(o) or len(set(map(normalize,o)))!=len(o):
                continue
            key = normalize(d)
            if not key or key in seen or len(tok.encode(direct(d,q,o),add_special_tokens=False))>(230 if k in FRESH else 155):
                continue
            seen.add(key)
            rows.append([k,*reorder(rng,d,q,o,y)])
            if len(rows)==(80 if k in FRESH else 2176):
                break
        print(k,len(rows),flush=True)
        if k in FRESH:
            assert len(rows)==80
            fresh.extend(rows)
        else:
            assert len(rows)==2176
            gate.extend(rows[:128])
            train.extend(rows[128:])
    rng.shuffle(train)
    raw = json.dumps(fresh).encode()
    (ROOT/'external.json').write_bytes(raw)
    (OUT/'external.json').write_text(json.dumps(dict(digest=sha256(raw).hexdigest(),sources=sources),indent=2))
    return train,gate,fresh,prior


def teacher_inputs(rows):
    from transformers import PreTrainedTokenizerFast
    from experiments.ray_v16 import verify
    path = ROOT/'nimble'
    spec = read(OUT/'teachers.json')
    for key in spec:
        for name,h in spec[key]['files'].items():
            if not name.endswith('.safetensors'):
                verify(ROOT/key/name,h)
    script = path/'parallel_schema.py'
    module = importlib.util.spec_from_file_location('nimble_schema',script)
    schema = importlib.util.module_from_spec(module)
    sys.modules[module.name] = schema
    module.loader.exec_module(schema)
    plain,nimble = [],[]
    for key in ('q35','nimble'):
        path = ROOT/key
        tok = PreTrainedTokenizerFast(tokenizer_file=str(path/'tokenizer.json'),
                chat_template=(path/'chat_template.jinja').read_text(),eos_token='<|im_end|>',pad_token='<|endoftext|>')
        letters = [tok.encode(c,add_special_tokens=False)[0] for c in 'ABCDEF']
        for k,d,q,o,_ in rows:
            if key=='q35':
                text = tok.apply_chat_template([dict(role='user',content=direct(d,q,o))],
                    tokenize=False,enable_thinking=False,add_generation_prompt=True)
                plain.append(tok.encode(text,add_special_tokens=False))
            else:
                p = schema.prepare_prompts(tok,d,{'answer':dict(type='enum',description=q,choices=o)},8192)
                assert p.candidate_ids[0]==letters[:len(o)]
                nimble.append(p.full_ids[0])
    return dict(q35=plain,nimble=nimble,letters=letters)


def pack():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    from experiments.ray162_s1mb import rows
    train,gate,fresh,prior = collect(tok)
    prior.extend(rows())
    pre,post = tok.apply_chat_template([dict(role='user',content='@@TEXT@@')],tokenize=False,
            add_generation_prompt=True,enable_thinking=False).split('@@TEXT@@')
    def enc(rows):
        return tok([pre+direct(d,q,o)+post for k,d,q,o,y in rows],add_special_tokens=False,
                   return_attention_mask=False).input_ids
    with ZipFile('runs/ray161/tokens.zip') as archive:
        def checked(key):
            raw = archive.read(key)
            assert sha256(raw).hexdigest()==read('checkpoints/ray-v16.1/data.json')['hashes'][key]
            return raw
        meta = json.loads(checked('meta.json'))
        values = np.frombuffer(checked('direct.bin'),'<i4')
    offsets = np.cumsum([0]+meta['lengths'])
    replay = Random(162).sample(range(12000),4096)+Random(162).sample(range(12000,100000),4096)
    cal = list(range(100000,102048))
    def seq(i):
        return values[offsets[i]:offsets[i+1]]
    ids = enc(train)+[seq(i) for i in replay]+enc(gate)+[seq(i) for i in cal]+enc(fresh+prior)
    labels = [r[-1] for r in train]+[meta['labels'][i] for i in replay]+[r[-1] for r in gate]+[meta['labels'][i] for i in cal]
    widths = [len(r[3]) for r in train]+[meta['widths'][i] for i in replay]+[len(r[3]) for r in gate]+[meta['widths'][i] for i in cal]+[len(r[3]) for r in fresh+prior]
    info = dict(splits=[16384,2560,5080],labels=labels,widths=widths,lengths=list(map(len,ids)),
                ids=meta['ids'],groups=[TRAIN.index(r[0]) for r in train[:2048]],teacher_n=2048,gate_n=512)
    assert len(labels)==18944 and len(ids)==len(widths)==24024
    hashes = [sha256(np.array(v,dtype='<i4').tobytes()).digest() for v in ids]
    assert not set(hashes[:16384])&set(hashes[16384:])
    assert not set(hashes[16384:18944])&set(hashes[18944:])
    teacher = teacher_inputs(gate+train[:2048]+fresh)
    raw = {'meta.json':json.dumps(info).encode(),'direct.bin':np.concatenate(ids).astype('<i4').tobytes(),
           'views.json':json.dumps(teacher).encode()}
    audit = dict(splits=info['splits'],train_tokens=sum(info['lengths'][:16384]),maximum=max(info['lengths']),
                 hashes={k:sha256(v).hexdigest() for k,v in raw.items()},
                 test_sha256=sha256(json.dumps(fresh+prior).encode()).hexdigest())
    print(audit)
    (OUT/'data.json').write_text(json.dumps(audit,indent=2))
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED) as z:
        for name,value in raw.items():
            z.writestr(name,value)


if __name__=='__main__':
    pack()
