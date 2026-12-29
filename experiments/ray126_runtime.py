"""CPU research API. Each instance serializes mutable adapter swaps."""
import json
import re
from threading import RLock
import torch
from safetensors.torch import load_file
from experiments.ray125_runtime import Nova as Previous, Session
from experiments.ray125_data import OUT as PREV,ROOT as OLD
from experiments.ray126_data import BASE,OUT,TASKS,encode,LIMIT
from experiments.ray_v126 import Router,language_head,pool


class Nova(Previous):
    def __init__(self,base=BASE):
        super().__init__('general',base)
        self.lock = RLock()
        self.router = Router().eval()
        self.router.load_state_dict(load_file(OUT/'router.safetensors'))
        self.language = language_head().eval()
        self.language.load_state_dict(load_file(OUT/'language.safetensors'))
        self.states = {t:load_file(PREV/f'{t}.safetensors') for t in TASKS[:4]}
        self.states['general'] = load_file(PREV.parent/'ray-v12.4/adaptive.safetensors')
        for k in ('distilled','supervised'):
            self.states[k] = load_file(OUT/f'{k}.safetensors')
        self.active = 'general'

    @torch.no_grad()
    def _activate(self,task):
        if self.active==task:
            return
        state = self.states[task]
        self.model.clf.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('head.')})
        weights = {k[4:]:v for k,v in state.items() if k.startswith('net.')}
        assert set(weights)=={k for k,p in self.net.named_parameters() if p.requires_grad}
        self.net.load_state_dict(weights,strict=False)
        self.model.mode = 'adaptive' if task=='general' else 'off'
        self.active = task

    @torch.inference_mode()
    def predict(self,pairs,actions=None,mode='hard'):
        if not pairs:
            raise ValueError('Provide at least one context and question')
        with self.lock:
            if actions is not None:
                self._activate('general')
                return super().predict(pairs,actions)
            if mode in ('distilled','supervised'):
                self._activate(mode)
                return super().predict(pairs)
            if mode not in ('hard','mix','confidence'):
                raise ValueError(mode)
            ids = torch.full((len(pairs),LIMIT),-1,dtype=torch.long)
            for i,t in enumerate(encode(self.tok,pairs)):
                ids[i,:len(t)] = torch.tensor(t)
            w,idx = self.router(ids).softmax(1).topk(2,dim=1)
            p = torch.zeros(len(pairs))
            for rank in range(1 if mode=='hard' else 2):
                use = torch.ones(len(pairs),dtype=torch.bool)
                if rank and mode=='confidence':
                    use = (w[:,0]<.85)|((p-.5).abs()<.15)
                for j,t in enumerate(TASKS):
                    subset = torch.where(use & (idx[:,rank]==j))[0]
                    if not len(subset):
                        continue
                    self._activate(t)
                    pred = super().predict([pairs[i] for i in subset.tolist()]).flatten()
                    if not rank:
                        p[subset] = pred
                    else:
                        weights = w[subset]
                        p[subset] = (weights[:,0]*p[subset]+weights[:,1]*pred)/weights.sum(1)
            return p[:,None]

    def session(self,policy,initial):
        return NaturalSession(self,policy,initial)

    @torch.inference_mode()
    def classify_edit(self,text,name):
        with self.lock:
            self._activate('general')
            question = 'What happened to the '+name+'? Present, absent or unchanged?'
            t = encode(self.tok,[(text,question)])[0]
            if len(t)>=LIMIT:
                raise ValueError('Edit too long')
            h = pool(self.net,torch.tensor([t]),torch.tensor([len(t)-1]),'lora')
            return self.language(h).softmax(1)[0]


class NaturalSession(Session):
    def update(self,command):
        # Preserve the parent's explicit command path.
        try:
            return super().update(command)
        except ValueError:
            pass
        words = re.findall(r'[a-z]+',command.lower())
        names = {name.lower():name for name in self.world.names}
        matches = [names[w] for w in words if w in names]
        if len(matches)!=1:
            raise ValueError('Expected exactly one named object')
        name = matches[0]
        p = self.ray.classify_edit(command,name)
        if p.argmax()==2:
            return self.world.snapshot()
        return super().update(('add ' if p.argmax()==0 else 'remove ')+name)


def audit():
    torch.set_num_threads(4)
    model = Nova()
    rows = json.loads((OLD/'local.json').read_text())
    ids = [i*160+j for j in range(4) for i in range(4)]
    pairs = [(rows[TASKS[i//160]][i%160][0],rows[TASKS[i//160]][i%160][1]) for i in ids]
    from experiments.ray126_eval import restore
    gpu,_ = restore()
    audit = {}
    for mode in ('hard','confidence','distilled','mix'):
        p = model.predict(pairs,mode=mode).flatten()
        audit[mode] = int(((p>.5)==torch.tensor(gpu[mode][ids]>.5)).sum())
    s = model.session('Boarding requires a passport and a visa.',dict(passport=1,visa=0,ticket=1,radio=0))
    audit['updates'] = [s.update(d) for d in ('My visa has arrived.','I misplaced my passport.','Do I need the radio?')]
    print(audit)
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))


if __name__=='__main__':
    audit()
