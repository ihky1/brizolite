"""Research inference. No teacher, API or task ID."""
from safetensors.torch import load_file
from experiments.ray14_predict import Decision as Base, encode, candidates, LIMIT, torch, pool
from experiments.ray142_data import OUT
from experiments.ray_v142 import Comparison


class Decision(Base):
    def __init__(self,variant='distilled',device='cpu'):
        if variant not in ('hard','soft','set','distilled'):
            raise ValueError(variant)
        super().__init__(OUT.parent/'ray-v14.1/single.safetensors',device)
        self.compare = Comparison(variant in ('set','distilled'))
        self.compare.load_state_dict(load_file(str(OUT/(variant+'.safetensors'))))
        self.compare.to(device).eval()

    @torch.inference_mode()
    def __call__(self,context,criterion,options=None):
        if options is None:
            return super().__call__(context,criterion)
        rows = encode(self.tok,candidates(context,criterion,options))
        if max(map(len,rows))>=LIMIT:
            raise ValueError('Shorten context, question or candidates.')
        features = []
        for i in range(0,len(rows),32):
            batch = rows[i:i+32]
            width = max(map(len,batch))
            x = torch.tensor([r+[0]*(width-len(r)) for r in batch],device=self.device)
            last = torch.tensor([len(r)-1 for r in batch],device=self.device)
            features.append(pool(self.net,x,last,'lora'))
        h = torch.cat(features)
        z = self.clf(h).view(1,-1)
        p = self.compare(h[None],z,torch.ones_like(z,dtype=torch.bool)).softmax(1)
        return dict(zip(options,p[0].tolist(),strict=True))
