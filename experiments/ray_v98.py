"""Language transfer on the v9.7 base backbone, preserving the rule contract."""
import gc
import json
import re
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from experiments.ray_v97 import Scaled, SEEDS, evaluate
from experiments.ray97_teacher import fetch, MODEL, REV
from experiments.prism07_model import Binder, features

OUT = Path('runs/ray98-model')
CKPT = Path('checkpoints/ray-v9.8')
ORD = ('first','second','third','fourth')


def restore(seed):
    net = Scaled('68m_base',seed)
    data = load_file(CKPT/f'core-{seed}.safetensors')
    assert data.keys()==net.trainable().keys()
    net.load_state_dict(data,strict=False)
    return net.eval()


def verify(text):
    # Only a noun phrase is free. The explanation enumerates the truth table.
    m = re.fullmatch(r'([a-z ]{3,42}) *\| *([12]) *, *([34]) *\| *([1-4]) *, *([1-4])',text.strip().lower())
    if not m:
        return []
    noun = m[1].strip()
    a,b,c,d = map(int,m.groups()[1:])
    if set((a,b,c,d))!={1,2,3,4} or set(noun.split()) & set((*ORD,'not','except','only','never')):
        return []
    x,y = ORD[a-1],ORD[b-1]
    result = []
    for neg,allowed in [(False,{a,b}),(True,{c,d})]:
        p = [a,b,9]+[7]*neg+[0]*(8-neg)
        assert evaluate(p)==sum(1<<(i-1) for i in allowed)
        phrase = 'neither' if neg else 'either'
        join = 'nor' if neg else 'or'
        result.extend([(f'To get {noun}, finish {phrase} {x} {join} {y}.',p),
                       (f'{noun.capitalize()} goes to '+('everyone but ' if neg else '')+f'the {x} and {y} finishers.',p)])
    return result


@torch.inference_mode()
def teacher():
    from transformers import AutoTokenizer,AutoModelForCausalLM
    root = Path('qwen')
    fetch(root)
    tok = AutoTokenizer.from_pretrained(root,padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(root,dtype=torch.bfloat16).cuda().eval()
    prompts = []
    for domain in 'music travel baking school gardening chess engineering camping history fashion racing photography writing fishing dance astronomy'.split():
        for a,b in [(1,3),(1,4),(2,3),(2,4)]:
            q = (f'Invent a short {domain} prize noun phrase with an article. Four places 1 through 4. '
                 f'Winners are {a},{b}. Explain by listing winners then remaining places. '
                 'Output only: prize phrase | winners | remaining. Example: a silver trophy | 1,3 | 2,4')
            prompts.append(tok.apply_chat_template([dict(role='user',content=q)],tokenize=False,add_generation_prompt=True))
    texts = []
    for i in range(0,len(prompts),16):
        batch = tok(prompts[i:i+16],padding=True,return_tensors='pt').to('cuda')
        ids = model.generate(**batch,max_new_tokens=32,do_sample=False)
        texts.extend(tok.batch_decode(ids[:,batch.input_ids.size(1):],skip_special_tokens=True))
    valid = sorted({t.strip().lower() for i,t in enumerate(texts) if verify(t) and
                    verify(t)[0][1][:2]==[1+(i%4)//2,3+i%2]})
    assert valid, 'No verified templates'
    print('Verified',len(valid),flush=True)
    (OUT/'teacher.json').write_text(json.dumps(dict(model=MODEL,revision=REV,accepted=valid,total=len(texts)),indent=2))
    return [r for t in valid for r in verify(t)]


def adapt():
    from types import SimpleNamespace
    from transformers import AutoModel,AutoTokenizer
    torch.manual_seed(98)
    enc = SimpleNamespace(encoder=AutoModel.from_pretrained('.ettin',reference_compile=False).cuda().eval(),
                          tokenizer=AutoTokenizer.from_pretrained('.ettin'))
    rows = json.loads(Path('commands.json').read_text())
    model = Binder('ettin',0)
    model.load_state_dict(load_file('binder.safetensors'))
    model.cuda()
    batches = [features([r['text'] for r in rows[i:i+128]],enc,{},'cuda') for i in range(0,len(rows),128)]
    h,m = [torch.cat(v) for v in zip(*batches)]
    y = torch.tensor([[r[k] for k in ('op','a','b')] for r in rows],device='cuda')
    opt = torch.optim.AdamW(model.parameters(),lr=.0003)
    for _ in range(4):
        for idx in torch.randperm(len(rows),device='cuda').split(128):
            o,p = model(h[idx],m[idx])
            loss = F.cross_entropy(o,y[idx,0])+F.cross_entropy(p.flatten(0,1),y[idx,1:].flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
    save_file(model.state_dict(),OUT/'binder.safetensors')


def run(seed,rows,real,extra):
    torch.manual_seed(seed)
    net = Scaled('68m_base',seed).restore(seed).cuda().train()
    dev = 'cuda'
    def encode(texts,length):
        return net.tok(texts,padding=True,max_length=length,truncation=True,return_tensors='pt').input_ids.cuda()
    x = encode([q for q,_ in rows+extra],64)
    y = torch.tensor([p for _,p in rows+extra],device=dev)
    bits = torch.tensor([[float(evaluate(p)>>i&1) for i in range(4)] for _,p in rows+extra],device=dev)
    rx = encode([q for q,_ in real],96)
    ry = torch.tensor([float(v) for _,v in real],device=dev)
    opt = torch.optim.AdamW([dict(params=net.heads.parameters(),lr=.00025),
                             dict(params=[p for p in net.base.parameters() if p.requires_grad],lr=.000012)],fused=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(2):
        for real_idx in torch.randperm(len(real),device=dev).split(16):
            idx = torch.cat([torch.randint(a,b,(n,),device=dev) for a,b,n in
                             [(0,64000,64),(64000,80000,32),(80000,len(x),16)]])
            opt.zero_grad()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                s,b = net(x[idx])
                _,r = net(rx[real_idx])
            loss = F.cross_entropy(s.float().flatten(0,1),y[idx].flatten())
            loss += .5*F.binary_cross_entropy_with_logits(b.float(),bits[idx])
            loss += .25*F.binary_cross_entropy_with_logits(r.float().mean(1),ry[real_idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.trainable().values(),1.)
            opt.step()
    torch.cuda.synchronize()
    assert torch.isfinite(loss)
    stats = dict(seconds=perf_counter()-start,peak=torch.cuda.max_memory_allocated())
    save_file({k:p.detach() for k,p in net.trainable().items()},OUT/f'core-{seed}.safetensors')
    print(seed,stats,flush=True)
    return stats


if __name__=='__main__':
    OUT.mkdir(parents=True)
    torch.set_num_threads(5)
    stats = dict(device=torch.cuda.get_device_name(),sources=json.loads(Path('sources.json').read_text()),
                 hashes={p:sha256(Path(p).read_bytes()).hexdigest() for p in ('real.json','rows.json','commands.json')})
    for fn in (teacher,adapt):
        start = perf_counter()
        result = fn()
        if result:
            extra = result
        stats[fn.__name__] = perf_counter()-start
        gc.collect()
        torch.cuda.empty_cache()
    rows,real = [json.loads(Path(p).read_text()) for p in ('rows.json','real.json')]
    stats['seeds'] = {s:run(s,rows,real,extra) for s in SEEDS}
    (OUT/'training.json').write_text(json.dumps(stats,indent=2))
