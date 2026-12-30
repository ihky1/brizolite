"""Research inference. Reuse Nova-15's scorer with a different claim compiler."""
from experiments.ray15_predict import Decision,load_base,adapt,merge,load_file,Path,json,scorer
from experiments.ray151_format import hypothesis


class Hypothesis(Decision):
    def __init__(self,base='runs/ray12/base',folder='checkpoints/ray-v15.1',device='cpu',adapter_only=False):
        folder = Path(folder)
        self.device = device
        self.tok,lm = load_base(base,device)
        self.tok.padding_side = 'right'
        self.net = lm.model
        adapt(self.net)
        updates = load_file(folder/'foundation.safetensors')
        assert set(updates)=={k for k,p in self.net.named_parameters() if p.requires_grad}
        self.net.load_state_dict(updates,strict=False)
        merge(self.net)
        ids = [self.tok.encode(c,add_special_tokens=False) for c in [*'ABCDEF','Yes','No']]
        assert all(len(v)==1 for v in ids)
        self.proj = lm.lm_head.weight[[v[0] for v in ids]].float()
        if adapter_only:
            # Raw Yes/No projection before fitting a residual head.
            self.stats = {'compat':{'final_T':1.}}
            self.heads = {'compat':None}
            return
        self.stats = json.loads((folder/'training.json').read_text())
        head = scorer('compat')
        head.load_state_dict(load_file(folder/'compat.safetensors'))
        self.heads = {'compat':head.eval().to(device)}

    def verify(self,context,criterion,answer):
        if not answer.strip():
            raise ValueError('Empty answer')
        return self._scores([hypothesis(context,criterion,answer)],'compat').item()

    def choose(self,context,criterion,options,mode='compat'):
        if (mode!='compat' or not 2<=len(options)<=6 or any(not o.strip() for o in options)
                or len({o.strip().casefold() for o in options})!=len(options)):
            raise ValueError('Expected 2–6 distinct options in verification mode')
        z = self._scores([hypothesis(context,criterion,o) for o in options],mode)
        return (z/self.stats[mode]['final_T']).softmax(0).tolist()
