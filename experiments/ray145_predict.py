"""Research inference with optional blank-context reference and reversal."""
from experiments.ray144_predict import Decision as Base,torch,tokens,MAX,last,aligned
from experiments.ray145_data import OUT


class Decision(Base):
    def __init__(self,path=OUT/'balanced.safetensors',device='cpu'):
        super().__init__(path,device)

    @torch.inference_mode()
    def __call__(self,context,criterion,options=None,*,calibrate=True,reverse=True):
        opts = ['No','Yes'] if options is None else list(options)
        contexts = [context,''] if calibrate else [context]
        orders = [opts,opts[::-1]] if reverse else [opts]
        rows = tokens(self.tok,[(d,criterion,v) for d in contexts for v in orders])
        n = max(map(len,rows))
        if n>MAX:
            raise ValueError('Shorten context, question or options.')
        x = torch.tensor([r+[0]*(n-len(r)) for r in rows],device=self.device)
        end = torch.tensor([len(r)-1 for r in rows],device=self.device)
        z = (last(self.net,x,end)@self.proj.T).view(len(contexts),len(orders),6)
        if reverse:
            a,b = aligned(z,torch.full((len(contexts),),len(opts),device=self.device))
            z = (a+b)/2
        else:
            z = z[:,0]
        scores = z[0]-.5*z[1] if calibrate else z[0]
        return dict(zip(opts,scores[:len(opts)].softmax(0).tolist(),strict=True))
