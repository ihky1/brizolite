"""Research inference using Nova-15 and the small Nova-15.2 router bundle."""
from experiments.ray15_predict import Decision,torch,Path,json,load_file,scorer,direct,compatibility
from experiments.ray152_format import compile_claims,np
from experiments.ray_v152 import gate,predict
from experiments.ray_v15 import last


class Semantic(Decision):
    def __init__(self,base='runs/ray12/base',folder='checkpoints/ray-v15.2',device='cpu'):
        super().__init__(base,device=device)
        folder = Path(folder)
        self.matrix = np.asarray(json.loads((folder/'templates.json').read_text()))
        self.temp = json.loads((folder/'training.json').read_text())['temp']
        self.router = gate()
        self.router.load_state_dict(load_file(folder/'router.safetensors'))
        self.router.to(device).eval()
        head = scorer('compat')
        head.load_state_dict(load_file(folder/'distilled.safetensors'))
        self.heads['distilled'] = head.eval().to(device)

    @torch.no_grad()
    def choose(self,context,criterion,options,mode='routed'):
        if mode in ('direct','compat'):
            return super().choose(context,criterion,options,mode)
        if (mode not in ('routed','rewritten','structural') or not 2<=len(options)<=6 or any(not o.strip() for o in options)
                or len({o.strip().casefold() for o in options})!=len(options)):
            raise ValueError('Expected 2–6 distinct choices in routed mode')
        claims,k = compile_claims(context,criterion,options,self.matrix)
        if mode=='structural' and not k:
            return super().choose(context,criterion,options,'direct')
        if mode in ('rewritten','structural'):
            z = self._scores(claims,'compat')
            return (z/self.temp['rewritten']).softmax(0).tolist()
        prompts = [direct(context,criterion,options),
                   *(compatibility(context,criterion,a) for a in options),*claims]
        texts = list(dict.fromkeys(prompts))
        batch = self.tok([self.tok.apply_chat_template([dict(role='user',content=t)],
                         tokenize=False,add_generation_prompt=True,enable_thinking=False)
                         for t in texts],add_special_tokens=False,padding=True,return_tensors='pt')
        if batch.input_ids.shape[1]>320:
            raise ValueError('Input exceeds 320 tokens')
        h = last(self.net,batch.input_ids.to(self.device),(batch.attention_mask.sum(1)-1).to(self.device))
        ordered = h[[texts.index(p) for p in prompts]]
        return predict(ordered,self.proj,self.heads,len(options),k,self.router,self.temp).tolist()
