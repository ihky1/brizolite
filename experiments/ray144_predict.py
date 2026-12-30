"""One local choice scorer for both binary and named options."""
from experiments.ray144_data import BASE,OUT,tokens,MAX
from experiments.ray_v144 import torch,load_base,load_file,adapt,last,aligned


class Decision:
    def __init__(self,path=OUT/'unified.safetensors',device='cpu'):
        self.device = device
        self.tok,lm = load_base(BASE,device)
        self.net = lm.model
        adapt(self.net)
        state = load_file(str(path))
        assert set(state)=={k for k,p in self.net.named_parameters() if p.requires_grad}
        self.net.load_state_dict(state,strict=False)
        self.net.eval()
        ids = [self.tok.encode(c,add_special_tokens=False)[0] for c in 'ABCDEF']
        self.proj = lm.lm_head.weight[ids].float()

    @torch.inference_mode()
    def __call__(self,context,criterion,options=None):
        opts = ['No','Yes'] if options is None else list(options)
        rows = tokens(self.tok,[(context,criterion,v) for v in (opts,opts[::-1])])
        n = max(map(len,rows))
        if n>MAX:
            raise ValueError('Shorten context, question or options.')
        x = torch.tensor([r+[0]*(n-len(r)) for r in rows],device=self.device)
        end = torch.tensor([len(r)-1 for r in rows],device=self.device)
        z = last(self.net,x,end)@self.proj.T
        a,b = aligned(z[None],torch.tensor([len(opts)],device=self.device))
        return dict(zip(opts,((a+b)/2).softmax(1)[0,:len(opts)].tolist(),strict=True))
