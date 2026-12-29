"""One causal pass. Native Yes minus No logit as initialized decision head."""
from copy import deepcopy
from pathlib import Path
import json
import os
from hashlib import sha256
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from transformers import AutoModelForCausalLM,AutoTokenizer
from experiments.ray12_data import BASE,CKPT,LIMIT,encode,WEIGHTS

ARMS = ('base','frozen','lora','partial')


class LowRank(nn.Module):
    def __init__(self,linear,rank=8):
        super().__init__()
        self.linear = linear
        self.down = nn.Linear(linear.in_features,rank,bias=False)
        self.up = nn.Linear(rank,linear.out_features,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.linear(x)+2*self.up(self.down(x.float())).to(x.dtype)


def split(lm,tok):
    lm.requires_grad_(False).eval()
    ids = [tok.encode(t,add_special_tokens=False) for t in ('Yes','No')]
    assert all(len(t)==1 for t in ids)
    w = lm.lm_head.weight[[r[0] for r in ids]].float()
    prefix = lm.model
    # Copy only the final blocks, never a second full token embedding.
    layers,embed = prefix.layers,prefix.embed_tokens
    prefix.layers = layers[-2:]
    prefix.embed_tokens = nn.Identity()
    tail = deepcopy(prefix)
    prefix.layers = layers[:-2]
    prefix.embed_tokens = embed
    prefix.norm = nn.Identity()
    return prefix,tail,w[0]-w[1]


class Decision(nn.Module):
    def __init__(self,tail,w,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.tail = deepcopy(tail)
        self.read = nn.Linear(len(w),1)
        self.read.weight.data.copy_(w[None])
        nn.init.zeros_(self.read.bias)
        if arm=='lora':
            for layer in self.tail.layers:
                a = layer.self_attn
                a.q_proj = LowRank(a.q_proj)
                a.v_proj = LowRank(a.v_proj)
        if arm=='partial':
            self.tail.layers.float().requires_grad_(True)
        if arm=='base':
            self.requires_grad_(False)

    def forward(self,x,last):
        if self.tail.layers[0].input_layernorm.weight.dtype==torch.float32:
            x = x.float()
        h = self.tail(inputs_embeds=x,use_cache=False).last_hidden_state
        return self.read(h[torch.arange(len(x),device=x.device),last].float()).flatten().float()


def setup(root,device):
    tok = AutoTokenizer.from_pretrained(root,local_files_only=True)
    dtype = torch.bfloat16 if device=='cuda' else torch.float32
    lm = AutoModelForCausalLM.from_pretrained(root,local_files_only=True,dtype=dtype,
                                              attn_implementation='sdpa').to(device).eval()
    total = sum(v.numel() for v in lm.parameters())
    return tok,*split(lm,tok),total


def inputs(rows,device):
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(r,dtype=torch.long) for r in rows],batch_first=True)
    return ids.to(device),torch.tensor([len(r)-1 for r in rows],device=device)


def predict(pairs,arm='base',root=BASE,device='cpu'):
    tok,prefix,tail,w,_ = setup(root,device)
    net = Decision(tail,w,arm).to(device).eval()
    if arm!='base':
        state = {}
        for file in sorted(CKPT.glob(arm+'-*.safetensors')):
            state.update(load_file(file))
        assert set(state)=={k for k,p in net.named_parameters() if p.requires_grad}
        net.load_state_dict(state,strict=False)
    with torch.inference_mode():
        ids,last = inputs(encode(tok,pairs),device)
        x = prefix(ids,use_cache=False).last_hidden_state
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
            return net(x,last).sigmoid().tolist()


@torch.no_grad()
def cache(prefix,key,meta):
    blob = Path(key+'.bin').read_bytes()
    assert sha256(blob).hexdigest()==meta['tokens_sha256']
    a = np.frombuffer(blob,'<i4').reshape(-1,LIMIT)
    lengths = (a!=-1).sum(1)
    groups = []
    for idx in np.array_split(np.argsort(lengths),int(np.ceil(len(a)/128))):
        ids = torch.tensor(a[idx,:lengths[idx].max()].clip(min=0),device='cuda',dtype=torch.long)
        h = prefix(ids,use_cache=False).last_hidden_state
        groups.append((h,torch.tensor(lengths[idx]-1,device='cuda'),torch.tensor(idx,device='cuda')))
    return groups


def clock():
    torch.cuda.synchronize()
    return perf_counter()


@torch.no_grad()
def evaluate(net,groups):
    result = {}
    for key,batches in groups.items():
        if key=='train':
            continue
        z = torch.empty(sum(len(x) for x,_,_ in batches),device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for h,last,idx in batches:
                z[idx] = net(h,last)
        assert torch.isfinite(z).all()
        result[key] = z.tolist()
    return result


@torch.no_grad()
def latency(prefix,net,rows):
    report = {}
    for size in (1,8):
        times = []
        for i in range(40):
            start = clock()
            ids,last = inputs(rows[i*size:i*size+size],'cuda')
            h = prefix(ids,use_cache=False).last_hidden_state
            with torch.autocast('cuda',dtype=torch.bfloat16):
                net(h,last)
            times.append((clock()-start)*1000)
        report[size] = np.percentile(times[8:],[50,95]).tolist()
    return report


def main():
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True)
    start = perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(17)
    with open('base/model.safetensors','rb') as f:
        import hashlib
        assert hashlib.file_digest(f,'sha256').hexdigest()==WEIGHTS
    tok,prefix,tail,w,total = setup('base','cuda')
    manifest = json.loads(Path('manifest.json').read_text())
    groups = {}
    for key,meta in manifest.items():
        groups[key] = cache(prefix,key,meta)
        print('cache',key,clock()-start,flush=True)
    rows = [r[r>=0].tolist() for r in np.fromfile('transfer.bin',dtype='<i4').reshape(-1,LIMIT)]
    y = torch.tensor(list(Path('labels.bin').read_bytes()),device='cuda',dtype=torch.float32)
    order = np.random.default_rng(17).permutation(len(groups['train']))
    meta = dict(device=torch.cuda.get_device_name(),base_parameters=total,
                deployed=sum(p.numel() for p in prefix.parameters())+sum(p.numel() for p in tail.parameters())+1025,
                cache_seconds=clock()-start,arms={})
    for arm in ARMS:
        torch.manual_seed(17)
        net = Decision(tail,w,arm).cuda().eval()
        params = {k:p for k,p in net.named_parameters() if p.requires_grad}
        begin = clock()
        if arm!='base':
            opt = torch.optim.AdamW([dict(params=list(net.read.parameters())),
                dict(params=[v for k,v in params.items() if k.startswith('tail.')])],fused=True)
            for i,j in enumerate(order):
                x,last,idx = groups['train'][j]
                scale = min(1,(i+1)/8)*(1-.8*i/len(order))
                for g,lr in zip(opt.param_groups,(.00015,.0004 if arm=='lora' else .000008)):
                    g['lr'] = lr*scale
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss = F.binary_cross_entropy_with_logits(net(x,last),y[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params.values(),1.)
                opt.step()
            assert torch.isfinite(loss)
        info = dict(seconds=clock()-begin,trainable=sum(v.numel() for v in params.values()),
                    steps=len(order) if arm!='base' else 0)
        logits = evaluate(net,groups)
        (out/f'{arm}.json').write_text(json.dumps(logits))
        info['ms'] = latency(prefix,net,rows)
        meta['arms'][arm] = info
        for key in ('read','tail.layers.0','tail.layers.1'):
            shard = {k:v.detach().contiguous() for k,v in params.items() if k.startswith(key+'.')}
            if shard:
                save_file(shard,out/f'{arm}-{key}.safetensors')
        print(arm,info,clock()-start,flush=True)
        del net
    meta.update(total_seconds=clock()-start,peak=torch.cuda.max_memory_allocated())
    (out/'training.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    main()
