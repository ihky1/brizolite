"""Optional multilingual decision branch, retaining the original Core-10 routes."""
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from collections import Counter
import gc
import json
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel,AutoTokenizer
from safetensors.torch import load_file,save_file
from experiments.ray_v10 import Universal,encode
from experiments.ray101_teacher import generate
from experiments.ray101_data import JUDGE,FITS

REV = '614241f622f53c4eeff9890bdc4f31cfecc418b3'
E5 = Path.home()/'.cache/huggingface/hub/models--intfloat--multilingual-e5-small/snapshots'/REV
OUT = Path('runs/ray101-model')
CKPT = Path('checkpoints/ray-v10.1')


def split(row):
    # All rating criteria and context variants of a question stay together.
    key = row[1].casefold() if row[-1] not in ('copa','deontology') else row[2].casefold()
    return int(sha256(key.encode()).hexdigest(),16)%10


def calibrate(logits,y):
    temp = torch.linspace(.5,4,71,device=y.device)
    error = ((logits[:,None]/temp).sigmoid()-y[:,None]).square().mean(0)
    return float(temp[error.argmin()])


class Judgment(nn.Module):
    def __init__(self,path=E5):
        super().__init__()
        self.core = Universal().load().requires_grad_(False)
        self.tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.multi = AutoModel.from_pretrained(path,local_files_only=True).requires_grad_(False)
        self.multi.encoder.layer[-2:].requires_grad_(True)
        self.head = nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,256),nn.GELU(),nn.Dropout(.15),nn.Linear(256,1))
        self.temp = 1.

    def params(self):
        return {k:v for k,v in self.named_parameters() if v.requires_grad}

    def load(self):
        weights = load_file(CKPT/'judgment-17.safetensors')
        assert weights.keys()==self.params().keys()
        self.load_state_dict(weights,strict=False)
        self.temp = json.loads((CKPT/'training.json').read_text())['temperature']
        return self.eval()

    def inputs(self,rows):
        c,q,d = zip(*(r[:3] for r in rows))
        text = [f'query: {a} Question: {b} Context: {s}' for a,b,s in zip(c,q,d)]
        ids = self.tok(text,padding=True,truncation=True,max_length=512,return_tensors='pt').input_ids
        x = torch.from_numpy(encode(self.core.tok,[b+' '+s for b,s in zip(q,d)],list(c))).long()
        return ids,x

    def forward(self,ids,core):
        mask = ids.ne(self.tok.pad_token_id)
        h = self.multi(input_ids=ids,attention_mask=mask).last_hidden_state
        pooled = (h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
        return self.head(torch.cat([h[:,0],pooled,core],1)).flatten().float()

    @torch.inference_mode()
    def rate(self,rows):
        out = []
        device = next(self.parameters()).device
        for i in range(0,len(rows),24):
            ids,x = self.inputs(rows[i:i+24])
            logits = self(ids.to(device),self.core.embed(x.to(device)))
            out.extend((logits/self.temp).sigmoid().tolist())
        return out

    def judge(self,question,situation='',criterion=JUDGE):
        return self.rate([(criterion,question,situation)])[0]


def run():
    OUT.mkdir(parents=True)
    torch.manual_seed(17)
    torch.set_num_threads(5)
    start = perf_counter()
    synthetic = generate()
    report = dict(teacher_seconds=perf_counter()-start,langs=dict(Counter(r[-1] for r in synthetic)),
                  sources=json.loads(Path('sources.json').read_text()))
    print('teacher',report,flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    rows = json.loads(Path('natural.json').read_text())+synthetic
    report['digest'] = sha256(json.dumps(rows).encode()).hexdigest()
    keys = sorted({sha256(r[1].casefold().strip().encode()).hexdigest() for r in rows})
    (OUT/'question-hashes.json').write_text(json.dumps(keys))
    net = Judgment('e5').cuda().eval()
    ids,x = net.inputs(rows)
    with torch.no_grad():
        core = torch.cat([net.core.embed(b.cuda()) for b in x.split(128)])
    lengths = ids.ne(net.tok.pad_token_id).sum(1)
    ids = ids.cuda()
    targets = torch.tensor([r[3] for r in rows],device='cuda')
    parts = torch.tensor([split(r) for r in rows])
    tr,cal,test = [(m.nonzero().flatten()) for m in (parts>=2,parts==1,parts==0)]
    opt = torch.optim.AdamW([dict(params=net.head.parameters(),lr=.0006),
                             dict(params=net.multi.encoder.layer[-2:].parameters(),lr=.00003)],fused=True)
    def predict(idx):
        width = int(lengths[idx].max())
        idx = idx.cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return net(ids[idx,:width],core[idx])
    torch.cuda.synchronize()
    start = perf_counter()
    for epoch in range(4):
        net.multi.train()
        net.head.train()
        batches = tr[torch.randperm(len(tr))].split(64)
        for idx in batches:
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(predict(idx),targets[idx.cuda()])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.params().values(),1.)
            opt.step()
        print('epoch',epoch+1,loss.item(),flush=True)
    torch.cuda.synchronize()
    report.update(seconds=perf_counter()-start,device=torch.cuda.get_device_name(),train=len(tr),
                  cal=len(cal),test=len(test),total=sum(p.numel() for p in net.parameters()),
                  trainable=sum(p.numel() for p in net.params().values()))
    net.eval()
    with torch.no_grad():
        def infer(index):
            return torch.cat([predict(b) for b in index.split(64)])
        temp = calibrate(infer(cal),targets[cal.cuda()])
        logits = infer(test)
        y = targets[test.cuda()]
        report.update(temperature=temp,raw_mse=float(((logits.sigmoid()-y)**2).mean()),
                      calibrated_mse=float((((logits/temp).sigmoid()-y)**2).mean()))
        for key in ('commonsense','justice','deontology','copa',JUDGE,FITS):
            keep = torch.tensor([rows[i][-1]==key or rows[i][0]==key for i in test],device='cuda')
            report[key] = dict(n=int(keep.sum()),agreement=float(((logits[keep]>0)==(y[keep]>.5)).float().mean()))
    save_file({k:p.detach() for k,p in net.params().items()},OUT/'judgment-17.safetensors')
    (OUT/'training.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    run()
