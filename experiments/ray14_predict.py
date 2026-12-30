"""Research inference. No task identifier, auxiliary model or manual routing."""
from experiments.ray12_data import BASE, LIMIT, encode
from experiments.ray14_data import OUT, candidates
from experiments.ray_v14 import load_base, head, adapt, restore, pool, torch


class Decision:
    def __init__(self, path=OUT/'relative.safetensors', device='cpu'):
        self.device = device
        self.tok,lm = load_base(BASE,device)
        self.net = lm.model
        adapt(self.net)
        self.clf = head(self.net,'lora').to(device)
        restore(self.net,self.clf,path)
        self.net.eval()
        self.clf.eval()

    @torch.inference_mode()
    def __call__(self,context,criterion,options=None):
        pairs = [(context,criterion)] if options is None else candidates(context,criterion,options)
        rows = encode(self.tok,pairs)
        if max(map(len,rows))>=LIMIT:
            raise ValueError('Shorten the input. The token budget includes the prompt and candidate.')
        logits = []
        for start in range(0,len(rows),32):
            batch = rows[start:start+32]
            width = max(map(len,batch))
            x = torch.tensor([r+[0]*(width-len(r)) for r in batch],device=self.device)
            last = torch.tensor([len(r)-1 for r in batch],device=self.device)
            logits.append(self.clf(pool(self.net,x,last,'lora')).flatten())
        z = torch.cat(logits)
        if options is None:
            options = ['No','Yes']
            z = torch.cat((torch.zeros_like(z),z))
        return dict(zip(options,z.softmax(0).tolist(),strict=True))
