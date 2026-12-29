"""One-pass Nova variants. Native generation is a separate diagnostic."""
from pathlib import Path
import hashlib
import json
import os
import re
from time import perf_counter
import numpy as np
from safetensors.torch import save_file,load_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
from experiments.ray12_data import BASE,LIMIT,WEIGHTS,encode
from experiments.ray_v12 import LowRank
from experiments.ray121_data import CKPT

ARMS = ('last','pair','multi','bidir','lora')
LAYERS = (8,17,27)


def parse(text,thinking):
    if thinking and '</think>' not in text:
        return None
    final = text.split('</think>')[-1].strip()
    match = re.match(r'^[*\s]*(yes|no)\b',final,re.I)
    return int(match[1].lower()=='yes') if match else None


def aligned(z,y,paired):
    loss = F.binary_cross_entropy_with_logits(z.float(),y.float())
    if not paired:
        return loss
    a,b,c,d = z.float().reshape(-1,4).unbind(1)
    return loss+.5*F.softplus(-torch.cat([a-b,a-c,d-b,d-c])).mean()


def adapt(net):
    for layer in net.layers:
        attn = layer.self_attn
        for key in ('q_proj','v_proj'):
            module = getattr(attn,key)
            setattr(attn,key,LowRank(module,8).to(module.weight.device))


def pool(net,ids,last,mode):
    # Right padding is invisible in causal mode. Mask all padded keys in bidirectional mode.
    valid = torch.arange(ids.size(1),device=ids.device)[None]<=last[:,None]
    mask = {'full_attention':valid[:,None,None,:]} if mode=='bidir' else None
    pooled = []
    def capture(layer,args,h):
        avg = (h*valid[...,None]).sum(1,dtype=torch.float32)/(last[:,None]+1)
        pooled.append(F.layer_norm(avg,(avg.size(1),)))
    hooks = []
    if mode in ('multi','bidir'):
        for i in LAYERS:
            hooks.append(net.layers[i].register_forward_hook(capture))
    try:
        h = net(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
    finally:
        for hook in hooks:
            hook.remove()
    tail = h[torch.arange(len(h),device=h.device),last].float()
    return torch.cat([F.layer_norm(tail,(tail.size(1),)),*pooled],1)


def head(net,mode):
    width = net.config.hidden_size*(4 if mode in ('multi','bidir') else 1)
    return nn.Sequential(nn.Linear(width,128),nn.GELU(),nn.Linear(128,1))


def load_base(path,device):
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,attn_implementation='sdpa',
              dtype=torch.bfloat16 if device=='cuda' else torch.float32).to(device)
    return tok,lm.eval().requires_grad_(False)


def predict(pairs,mode='pair',path=BASE,device='cpu'):
    if mode not in ARMS:
        raise ValueError(mode)
    tok,lm = load_base(path,device)
    net = lm.model
    if mode=='lora':
        adapt(net)
    clf = head(net,mode).to(device).eval()
    state = load_file(CKPT/f'{mode}.safetensors')
    clf.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('head.')})
    updates = {k[4:]:v for k,v in state.items() if k.startswith('net.')}
    assert updates.keys()=={k for k,p in net.named_parameters() if p.requires_grad}
    net.load_state_dict(updates,strict=False)
    result = []
    with torch.inference_mode():
        for i in range(0,len(pairs),32):
            rows = encode(tok,pairs[i:i+32])
            ids = nn.utils.rnn.pad_sequence([torch.tensor(r) for r in rows],batch_first=True).to(device)
            last = torch.tensor([len(r)-1 for r in rows],device=device)
            result.extend(clf(pool(net,ids,last,mode)).flatten().sigmoid().tolist())
    return result


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def batches(a,size=128):
    lengths = (a!=-1).sum(1)
    for idx in np.array_split(np.argsort(lengths),int(np.ceil(len(a)/size))):
        ids = torch.tensor(a[idx,:lengths[idx].max()].clip(min=0),device='cuda',dtype=torch.long)
        yield ids,torch.tensor(lengths[idx]-1,device='cuda'),torch.tensor(idx,device='cuda')


@torch.no_grad()
def cache(net,data,mode):
    result = {}
    for key,a in data.items():
        feats = torch.empty(len(a),4096,device='cuda')
        for ids,last,idx in batches(a):
            feats[idx] = pool(net,ids,last,mode)
        result[key] = feats
    return result


@torch.inference_mode()
def native(lm,tok,rows,thinking):
    start = clock()
    preds,lengths,times = [],[],[]
    for i in range(0,len(rows),320):
        chunk = rows[i:i+320]
        n = max(map(len,chunk))
        x = torch.tensor([[tok.pad_token_id]*(n-len(r))+r for r in chunk],device='cuda')
        mask = torch.tensor([[0]*(n-len(r))+[1]*len(r) for r in chunk],device='cuda')
        begin = clock()
        generated = lm.generate(x,attention_mask=mask,do_sample=False,max_new_tokens=256 if thinking else 8,
                                use_cache=True,pad_token_id=tok.pad_token_id)
        tokens = generated[:,n:].cpu()
        times.append(clock()-begin)
        lengths.extend(tokens.ne(tok.pad_token_id).sum(1).tolist())
        # Retain only the parsed decision and token count, never intermediate reasoning.
        preds.extend(parse(s,thinking) for s in tok.batch_decode(tokens,skip_special_tokens=False))
    return dict(predictions=preds,lengths=lengths,batch_seconds=times,seconds=clock()-start)


def schedule(data):
    rng = np.random.default_rng(17)
    # First half consists of intact (yes,no,no,yes) squares, second half natural rows.
    a = data['train']
    squares = (rng.permutation(3072)[:,None]*4+np.arange(4)).reshape(-1,64)
    natural = (12288+np.argsort((a[12288:]!=-1).sum(1))).reshape(-1,64)
    order = [(True,i) for i in squares]+[(False,i) for i in natural]
    rng.shuffle(order)
    return [(g,torch.tensor(idx,device='cuda'),int((a[idx]!=-1).sum(1).max())) for g,idx in order]


@torch.no_grad()
def timing(net,clf,mode,transfer):
    report = {}
    for size in (1,8):
        elapsed = []
        for i in range(25):
            a = transfer[i*size:i*size+size]
            start = clock()
            lens = (a!=-1).sum(1)
            ids = torch.tensor(a[:,:lens.max()].clip(min=0),device='cuda',dtype=torch.long)
            clf(pool(net,ids,torch.tensor(lens-1,device='cuda'),mode))
            elapsed.append((clock()-start)*1000)
        report[size] = np.percentile(elapsed[5:],[50,95]).tolist()
    return report


def train(net,mode,data,cached,order,y,out):
    torch.manual_seed(17)
    if mode=='lora':
        adapt(net)
    clf = head(net,mode).cuda()
    adapters = {k:v for k,v in net.named_parameters() if v.requires_grad}
    opt = torch.optim.AdamW([dict(params=clf.parameters()),dict(params=list(adapters.values()))],fused=True)
    if mode=='lora':
        x = torch.tensor(data['train'].clip(min=0),device='cuda',dtype=torch.long)
        last = torch.tensor((data['train']!=-1).sum(1)-1,device='cuda')
    start = clock()
    for i,(square,idx,n) in enumerate(order):
        for group,peak in zip(opt.param_groups,(.0005,.00015)):
            group['lr'] = peak*min(1,(i+1)/25)*(1-.9*i/len(order))
        opt.zero_grad(set_to_none=True)
        if mode=='lora':
            z = pool(net,x[idx,:n],last[idx],mode)
        else:
            z = cached['train'][idx,:clf[0].in_features]
        loss = aligned(clf(z).flatten(),y[idx],square and mode!='last')
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*clf.parameters(),*adapters.values()],1.)
        opt.step()
        if mode=='lora' and i%96==0:
            print(mode,i,loss.item(),clock()-start,flush=True)
    seconds = clock()-start
    assert torch.isfinite(loss)
    params = {**{'net.'+k:v for k,v in adapters.items()},**{'head.'+k:v for k,v in clf.named_parameters()}}
    save_file({k:v.detach() for k,v in params.items()},out/f'{mode}.safetensors')
    result = {}
    with torch.no_grad():
        for key,a in data.items():
            if key=='train':
                continue
            if mode=='lora':
                scores = torch.empty(len(a),device='cuda')
                for ids,pos,idx in batches(a):
                    scores[idx] = clf(pool(net,ids,pos,mode)).flatten()
            else:
                scores = clf(cached[key][:,:clf[0].in_features]).flatten()
            assert torch.isfinite(scores).all()
            result[key] = scores.tolist()
    (out/f'{mode}.json').write_text(json.dumps(result))
    return dict(seconds=seconds,steps=len(order),trainable=sum(v.numel() for v in params.values()),
                ms=timing(net,clf,mode,data['transfer']))


def main():
    start = perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(17)
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True)
    with open('base/model.safetensors','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==WEIGHTS
    tok,lm = load_base('base','cuda')
    manifest = json.loads(Path('manifest.json').read_text())
    data = {}
    for k,item in manifest.items():
        blob = Path(k+'.bin').read_bytes()
        assert hashlib.sha256(blob).hexdigest()==item['tokens_sha256']
        data[k] = np.frombuffer(blob,'<i4').reshape(-1,LIMIT)
    raw = Path('labels.bin').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==manifest['train']['labels_sha256']
    y = torch.tensor(list(raw),device='cuda',dtype=torch.float32)
    order = schedule(data)
    meta = dict(device=torch.cuda.get_device_name(),parameters=sum(v.numel() for v in lm.parameters()),arms={})
    for think in (False,True):
        rows = json.loads(Path('thinking.json').read_text()) if think else [r[r!=-1].tolist() for r in data['transfer']]
        gen = native(lm,tok,rows,think)
        name = 'thinking' if think else 'native'
        (out/f'{name}.json').write_text(json.dumps(gen))
        print(name,gen['seconds'],gen['predictions'].count(None),flush=True)
    for mode in ARMS:
        if mode in ('last','bidir'):
            begin = clock()
            features = cache(lm.model,data,'multi' if mode=='last' else 'bidir')
            meta[mode+'_cache_s'] = clock()-begin
        info = train(lm.model,mode,data,features,order,y,out)
        meta['arms'][mode] = info
        print(mode,info,clock()-start,flush=True)
        if mode in ('multi','bidir'):
            features = None
    meta.update(total_seconds=clock()-start,peak=torch.cuda.max_memory_allocated())
    (out/'training.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    main()
