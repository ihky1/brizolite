"""Word pointers over the full command, plus a shared object-level transition."""
import torch
from torch import nn
from torch.nn import functional as F
from .prism07_data import WORD, OPS, UNARY

WIDTH = 40


def features(texts, encoder, vocab, device):
    words = [list(WORD.finditer(t)) for t in texts]
    if not all(0<len(w)<=WIDTH for w in words):
        raise ValueError("Commands require 1 to 40 words")
    valid = torch.arange(WIDTH)[None] < torch.tensor([len(w) for w in words])[:,None]
    if encoder is None:
        ids = [[vocab.get(m.group().lower(),1) for m in w]+[0]*(WIDTH-len(w)) for w in words]
        return torch.tensor(ids,device=device),valid.to(device)
    batch = encoder.tokenizer(texts,return_offsets_mapping=True,padding=True,return_tensors="pt")
    spans = batch.pop("offset_mapping")
    if spans.shape[1]>128:
        raise ValueError("Command exceeds 128 tokens")
    starts = torch.tensor([[m.start() for m in w]+[-1]*(WIDTH-len(w)) for w in words])
    # Select the first subtoken covering each word's first character.
    cover = (spans[:,None,:,0]<=starts[:,:,None]) & (spans[:,None,:,1]>starts[:,:,None])
    if not cover.any(-1)[valid].all():
        raise ValueError("Token alignment failed")
    idx = cover.long().argmax(-1).to(device)
    with torch.no_grad():
        batch = batch.to(device)
        h = encoder.encoder(input_ids=batch.input_ids,attention_mask=batch.attention_mask).last_hidden_state
        return h.gather(1,idx[:,:,None].expand(-1,-1,h.size(-1))),valid.to(device)


class Binder(nn.Module):
    def __init__(self,mode,size):
        super().__init__()
        self.mode = mode
        if mode=="ettin":
            self.tokens = nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.GELU())
            self.op = nn.Linear(256,len(OPS))
            self.pointer = nn.Linear(128,2)
        else:
            # Additive lookup weights implement linear models on one-hot word features.
            self.op_weights = nn.Embedding(size,len(OPS),padding_idx=0)
            self.local = nn.Embedding(size,7*2,padding_idx=0)
            nn.init.zeros_(self.op_weights.weight)
            nn.init.zeros_(self.local.weight)

    def forward(self,x,valid):
        if self.mode=="ettin":
            h = self.tokens(x)
            avg = (h*valid[...,None]).sum(1)/valid.sum(1,keepdim=True)
            peak = h.masked_fill(~valid[...,None],-1e4).amax(1)
            op = self.op(torch.cat([avg,peak],1))
            ptr = self.pointer(h)
        else:
            op = self.op_weights(x).sum(1)
            window = F.pad(x,(3,3)).unfold(1,7,1)
            ptr = self.local.weight.view(-1,7,2)[window,torch.arange(7,device=x.device)].sum(2)
        return op,ptr.masked_fill(~valid[...,None],-1e4).transpose(1,2)


def resolve(names,text,ids):
    op,i,j = ids
    words = WORD.findall(text)
    try:
        a = names.index(words[i])
        b = a if op in UNARY else names.index(words[j])
    except (ValueError,IndexError):
        return None
    if op not in UNARY and a==b:
        return None
    return op,a,b


class Dynamics(nn.Module):
    def __init__(self,arm,bank):
        super().__init__()
        self.arm = arm
        self.register_buffer("bank",bank)
        self.operation = nn.Embedding(len(OPS),32)
        self.net = nn.Sequential(nn.Linear(58,192),nn.GELU(),nn.Linear(192,192),nn.GELU(),
                                 nn.Linear(192,8 if arm=="ce" else 256))

    def forward(self,initial,actions,hard=False):
        device = initial.device
        values = torch.arange(8,device=device)
        state = (initial[...,None]==values).float()
        rows = torch.arange(len(state),device=device)
        slots = torch.arange(initial.size(1),device=device)[None]
        raw_steps,states = [],[]
        for action in actions.unbind(1):
            op,a,b = action.unbind(1)
            roles = torch.stack((slots==a[:,None],slots==b[:,None]),-1).float()
            context = torch.cat((self.operation(op),state[rows,a],state[rows,b]),-1)
            raw = self.net(torch.cat((state,roles,context[:,None].expand(-1,state.size(1),-1)),2))
            logits = raw if self.arm=="ce" else 10*(raw@self.bank.T)
            state = (logits.argmax(-1,keepdim=True)==values).float() if hard else logits.softmax(-1)
            if not hard:
                raw_steps.append(raw)
            states.append(state)
        return (None if hard else torch.stack(raw_steps,1)),torch.stack(states,1)


def constrained(names,text,op,logits):
    candidates = [(i,names.index(w)) for i,w in enumerate(WORD.findall(text)) if w in names]
    if not candidates:
        return None
    a = b = max(candidates,key=lambda x:logits[0][x[0]])[1]
    if op not in UNARY:
        pairs = [(logits[0][i]+logits[1][j],src,dst) for i,src in candidates for j,dst in candidates if src!=dst]
        if not pairs:
            return None
        _,a,b = max(pairs)
    return op,a,b
