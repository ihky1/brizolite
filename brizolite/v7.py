"""Episodic binary decisions over three ordered integers, with a frozen Nano Joint."""
from pathlib import Path
import torch
from torch import nn
from torch.nn.functional import normalize
from safetensors.torch import load_file
from .v3 import NanoV3


def render(x):
    if len(x)!=3 or any(type(v)!=int or not 1<=v<=12 for v in x):
        raise ValueError("Expected three integers from 1 through 12.")
    return ",".join(map(str,x))


def prompt(xs,ys,query):
    state = " ".join(f"{render(x)}={'Yes' if y else 'No'};" for x,y in zip(xs,ys,strict=True))
    return state+" "+render(query)+"=?", "Which label follows the examples?"


@torch.no_grad()
def features(model,rows):
    # Identical record encoding at training time and at inference. No task ID.
    h = []
    for i in range(0,len(rows),64):
        block = model.encode([render(x) for x in rows[i:i+64]])
        h.extend(v[1:-1].mean(0) for v in block)
    emb = normalize(torch.stack(h),dim=-1)*4
    values = (torch.tensor(rows,device=emb.device,dtype=emb.dtype)-5)/3
    return torch.cat([emb,values],dim=-1)


class RuleHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(259,128),nn.GELU(),nn.Linear(128,96),
                                 nn.GELU(),nn.Linear(96,64))

    def forward(self,records,labels):
        # Last row is the query. A new kernel ridge classifier per episode.
        phi = normalize(self.net(records),dim=-1)
        support = phi[:,:-1]
        k = support @ support.transpose(1,2)
        eye = torch.eye(k.shape[1],device=k.device)
        weights = torch.linalg.solve(k+.08*eye,labels.unsqueeze(-1))
        return 4*(phi[:,-1:] @ support.transpose(1,2) @ weights).flatten()


class Nano7:
    def __init__(self,root=".",seed=17,base=None):
        root = Path(root)
        self.model = NanoV3("joint",str(base or root/".ettin")).restore(
            root/"checkpoints/nano-v6.6/full"/f"joint-{seed}.safetensors").requires_grad_(False)
        self.head = RuleHead().eval()
        self.head.load_state_dict(load_file(root/"checkpoints/nano-v7"/f"rule-{seed}.safetensors"))

    def predict(self,state,questions):
        return self.model.predict(state,questions)

    @torch.inference_mode()
    def demonstrate(self,examples,query):
        """examples = [((a,b,c), bool), ...]. No changes to model weights."""
        if not 2<=len(examples)<=12:
            raise ValueError("Supply 2–12 demonstrations.")
        rows,ys = zip(*examples)
        if any(type(y)!=bool for y in ys) or len(set(ys))!=2:
            raise ValueError("Use boolean labels with both classes represented.")
        if len(set(map(render,rows)))!=len(rows) or render(query) in set(map(render,rows)):
            raise ValueError("Use distinct examples and a fresh query.")
        x = features(self.model,[*rows,query])
        y = torch.tensor([ys],dtype=torch.float32)*2-1
        score = self.head(x[None],y).item()
        return dict(answer="Yes" if score>0 else "No",margin=score)
