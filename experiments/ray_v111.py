"""One frozen Ray Core-11 encoder with a small relational classifier."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import perf_counter
import numpy as np
from safetensors.torch import save_file,load_file
import torch
from torch import nn
import torch.nn.functional as F
from experiments.ray_v11 import restore,E5
from experiments.ray111_data import generate

ROOT = Path('checkpoints/ray-v11.1')
ARMS = ('complete','no_binding','no_compare','no_attention','no_logic','no_teacher','plain')
NUM = re.compile(r'(?<![\w.,])\d{1,6}(?!\w|[.,]\d)')


def values(doc):
    nums = list(NUM.finditer(doc))
    if len(nums)!=2:
        return [0.,0.,0.,0.]
    a,b = (int(m[0]) for m in nums)
    return [1.,a/150,b/150,float(np.tanh((a-b)/3))]


@torch.no_grad()
def features(net,ids,nums):
    z,m = net.features(ids)
    avg = lambda mask: (z*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
    pooled = net.shared(torch.cat([z[:,0],avg(m)],1))
    base = net.tasks.binary(pooled)
    special = ids.eq(net.tok.sep_token_id)
    part = special.cumsum(1)
    q = avg((part==0)&ids.ne(net.tok.cls_token_id)&m)
    doc = (part>=2)&m&~special
    # Keep ordered token spans for the two object slots, plus question attention.
    boundary = doc & ids.eq(net.tok.convert_tokens_to_ids('.'))
    preceding = boundary.long().cumsum(1)-boundary.long()
    first = doc & torch.where(boundary.sum(1,keepdim=True)>=2,preceding==0,
                              doc.cumsum(1)*2<=doc.sum(1,keepdim=True)+1)
    return pooled,base,q,avg(first),avg(doc&~first),z[:,:48],doc[:,:48],nums


def batch(net,pairs):
    device = next(net.parameters()).device
    return features(net,net.inputs(pairs),torch.tensor([values(d) for d,_ in pairs],device=device))


class Relation(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm = arm
        self.query = nn.Linear(192,48)
        self.key = nn.Linear(192,48)
        self.bind = nn.Sequential(nn.Linear(384,64),nn.GELU())
        self.cmp = nn.Sequential(nn.Linear(4,32),nn.GELU(),nn.Linear(32,32))
        self.mix = nn.Sequential(nn.LayerNorm(256+192+192+128),nn.Linear(768,128),nn.GELU())
        self.out = nn.Linear(128,1)
        self.direction = nn.Linear(128,32)

    def forward(self,p,base,q,a,b,tokens,valid,nums):
        w = (self.key(tokens)*self.query(q)[:,None]).sum(2)/7
        w = w.masked_fill(~valid,-1e4).softmax(1)*valid
        ctx = (w[:,:,None]*tokens).sum(1)
        if self.arm in ('no_attention','plain'):
            ctx = torch.zeros_like(ctx)
        slots = torch.cat([self.bind(torch.cat([v,q],1)) for v in (a,b)],1)
        if self.arm in ('no_binding','plain'):
            slots = torch.zeros_like(slots)
        h = self.mix(torch.cat([p,q,ctx,slots],1))
        value = (self.direction(h)*self.cmp(nums)).sum(1)*nums[:,0]
        if self.arm in ('no_compare','plain'):
            value = torch.zeros_like(value)
        return self.out(h).flatten()+value+.25*base.flatten()


def consistency(z):
    p = z.view(-1,2,2).sigmoid()
    return ((p.sum(1)-1)**2+(p.sum(2)-1)**2).mean()


def teacher(pairs):
    from experiments.ray97_teacher import fetch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    root = Path('qwen')
    fetch(root)
    tok = AutoTokenizer.from_pretrained(root,padding_side='left')
    t = AutoModelForCausalLM.from_pretrained(root,dtype=torch.bfloat16).cuda().eval()
    ids = [tok.encode(x,add_special_tokens=False) for x in ('Yes','No')]
    assert all(len(x)==1 for x in ids)
    unique = list(dict.fromkeys(pairs))
    result = {}
    with torch.inference_mode():
        for i in range(0,len(unique),128):
            chunk = unique[i:i+128]
            texts = [tok.apply_chat_template([dict(role='user',content=f'Answer Yes or No only.\nText: {d}\nQuestion: {q}')],
                     tokenize=False,add_generation_prompt=True) for d,q in chunk]
            x = tok(texts,padding=True,return_tensors='pt').to('cuda')
            z = t(**x,use_cache=False,logits_to_keep=1).logits[:,-1,[v[0] for v in ids]]
            result.update(zip(chunk,z.float().softmax(1)[:,0].tolist()))
    return torch.tensor([result[p] for p in pairs])


def main():
    start = perf_counter()
    torch.set_num_threads(5)
    out = Path(os.environ['RAY111_OUTPUT'])
    out.mkdir(parents=True)
    E5.parent.mkdir(parents=True,exist_ok=True)
    if not E5.exists():
        E5.symlink_to(Path('e5').resolve(),target_is_directory=True)
    pairs = [p for group in generate() for p in group]
    hard = torch.tensor([1.,0.,0.,1.]).repeat(len(pairs)//4)
    meta = dict(seed=17,rows=len(pairs),distinct=len(set(pairs)),digest=sha256(json.dumps(pairs).encode()).hexdigest(),
                device=torch.cuda.get_device_name(),arms={})
    soft = hard
    try:
        import subprocess,sys
        subprocess.run([sys.executable,'-m','experiments.ray_v111','--teacher'],timeout=225,check=True)
        soft = load_file('fresh.safetensors')['soft']
        assert torch.isfinite(soft).all()
        meta.update(teacher_rows=len(pairs),teacher_accuracy=((soft>.5)==hard.bool()).float().mean().item())
    except Exception as exc:
        print('Fresh teacher unavailable',type(exc).__name__,flush=True)
        meta.update(teacher_rows=0,teacher_error=type(exc).__name__)
        soft = hard
    meta['teacher_seconds'] = perf_counter()-start
    print(meta,flush=True)
    torch.cuda.empty_cache()
    net = restore('full').cuda().eval().requires_grad_(False)
    meta['parent_parameters'] = sum(p.numel() for p in net.parameters())
    blob = Path('natural.bin').read_bytes()
    assert sha256(blob).hexdigest()==json.loads(Path('natural.json').read_text())['sha256']
    data = np.frombuffer(blob,'<f4').reshape(-1,129)[:8192]
    targets = torch.tensor(data[:,-1])
    y = torch.cat([hard,targets.round()]).cuda()
    distill = torch.cat([.65*hard+.35*soft,targets]).cuda()
    save_file(dict(soft=soft),out/'teacher.safetensors')
    cached = []
    for i in range(0,len(pairs),256):
        ids = net.inputs(pairs[i:i+256])
        ids = F.pad(ids,(0,max(0,48-ids.size(1))),value=net.tok.pad_token_id)
        nums = torch.tensor([values(d) for d,_ in pairs[i:i+256]],device='cuda')
        cached.append(features(net,ids,nums))
    for i in range(0,len(data),256):
        ids = torch.tensor(data[i:i+256,:128],device='cuda',dtype=torch.long)
        docs = net.tok.batch_decode(ids,skip_special_tokens=True)
        cached.append(features(net,ids,torch.tensor([values(d) for d in docs],device='cuda')))
    tensors = [torch.cat(items) for items in zip(*cached)]
    del cached,net
    meta['prep_seconds'] = perf_counter()-start
    print('Cached',meta['prep_seconds'],flush=True)
    for arm in ARMS:
        torch.manual_seed(17)
        head = Relation(arm).cuda()
        opt = torch.optim.AdamW(head.parameters(),lr=.001,fused=True)
        target = y if arm=='no_teacher' else distill
        begin = perf_counter()
        for i in range(900):
            groups = torch.randint(len(pairs)//4,(48,1),device='cuda')
            ids = torch.cat([(groups*4+torch.arange(4,device='cuda')).flatten(),
                             torch.randint(len(pairs),len(y),(64,),device='cuda')])
            z = head(*(v[ids] for v in tensors))
            loss = F.binary_cross_entropy_with_logits(z,target[ids])
            if arm not in ('no_logic','plain'):
                loss += .4*consistency(z[:192])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
            opt.step()
        assert torch.isfinite(loss)
        meta['arms'][arm] = dict(parameters=sum(p.numel() for p in head.parameters()),
                                 steps=900,loss=loss.item(),seconds=perf_counter()-begin)
        save_file(head.state_dict(),out/f'{arm}.safetensors')
        print(arm,meta['arms'][arm],flush=True)
    meta.update(seconds=perf_counter()-start,peak=torch.cuda.max_memory_allocated())
    (out/'training.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    import sys
    if '--teacher' in sys.argv:
        save_file(dict(soft=teacher([p for g in generate() for p in g])),'fresh.safetensors')
    else:
        main()


def load_head(arm='complete'):
    if arm not in ARMS:
        raise ValueError(arm)
    head = Relation(arm)
    head.load_state_dict(load_file(ROOT/f'{arm}.safetensors'))
    return head.eval()


@torch.inference_mode()
def score(net,head,pairs):
    return [v for i in range(0,len(pairs),64)
            for v in head(*batch(net,pairs[i:i+64])).tolist()]
