"""Research inference with one shared Qwen model. No teacher or remote calls."""
from experiments.ray_v15 import load_base,adapt,merge,load_file,torch,Path,json,last,classify,scorer
from experiments.ray15_format import direct,compatibility


class Decision:
    def __init__(self,base='runs/ray12/base',folder='checkpoints/ray-v15',device='cpu'):
        folder = Path(folder)
        self.device = device
        self.tok,lm = load_base(base,device)
        self.tok.padding_side = "right"
        self.net = lm.model
        adapt(self.net)
        updates = load_file(folder/'foundation.safetensors')
        assert set(updates)=={k for k,p in self.net.named_parameters() if p.requires_grad}
        self.net.load_state_dict(updates,strict=False)
        merge(self.net)
        ids = [self.tok.encode(c,add_special_tokens=False) for c in [*'ABCDEF','Yes','No']]
        assert all(len(v)==1 for v in ids)
        self.proj = lm.lm_head.weight[[v[0] for v in ids]].float()
        self.heads = {}
        self.stats = json.loads((folder/'training.json').read_text())
        for mode in ('compat','direct'):
            head = scorer(mode)
            head.load_state_dict(load_file(folder/f'{mode}.safetensors'))
            self.heads[mode] = head.eval().to(device)

    @torch.no_grad()
    def _scores(self,prompts,mode):
        texts = [self.tok.apply_chat_template([dict(role='user',content=t)],tokenize=False,
                 add_generation_prompt=True,enable_thinking=False) for t in prompts]
        batch = self.tok(texts,add_special_tokens=False,padding=True,return_tensors='pt')
        if batch.input_ids.shape[1]>256:
            raise ValueError('Prompt exceeds the evaluated window of 256 tokens')
        end = batch.attention_mask.sum(1)-1
        h = last(self.net,batch.input_ids.to(self.device),end.to(self.device))
        return classify(mode,h,self.proj,self.heads[mode]).flatten()

    def verify(self,context,criterion,answer):
        """Raw Yes-minus-No margin. Zero is an experimental threshold."""
        if not answer.strip():
            raise ValueError('Empty answer')
        return self._scores([compatibility(context,criterion,answer)],'compat').item()

    def choose(self,context,criterion,options,mode='compat'):
        if (not 2<=len(options)<=6 or any(not o.strip() for o in options)
                or len({o.strip().casefold() for o in options})!=len(options)):
            raise ValueError('Expected 2–6 distinct nonempty options')
        if mode=='compat':
            prompts = [compatibility(context,criterion,o) for o in options]
        elif mode=='direct':
            prompts = [direct(context,criterion,options)]
        else:
            raise ValueError(mode)
        z = self._scores(prompts,mode)[:len(options)]
        return (z/self.stats[mode]['final_T']).softmax(0).tolist()
