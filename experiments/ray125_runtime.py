"""Research CPU API. One active task per instance, independent user sessions."""
import json
import torch
from safetensors.torch import load_file
from experiments.ray124_audit import Nova as Parent
from experiments.ray125_data import BASE,OUT,TASKS,ROOT
from experiments.ray125_memory import SlotWriter,World


class Nova(Parent):
    def __init__(self,task='general',base=BASE):
        if task not in ('general',*TASKS):
            raise ValueError(task)
        super().__init__(base)
        self.task = task
        if task=='general':
            self.writer = SlotWriter().eval()
            self.writer.load_state_dict(load_file(OUT/'writer.safetensors'))
            # Keep original gate feedback, and a distinct action forecaster.
            from experiments.ray_v123 import Simulator
            self.prism = Simulator().eval()
            self.prism.load_state_dict(load_file(OUT/'prism.safetensors'))
        else:
            state = load_file(OUT/f'{task}.safetensors')
            self.model.clf.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('head.')})
            weights = {k[4:]:v for k,v in state.items() if k.startswith('net.')}
            assert set(weights)=={k for k,p in self.net.named_parameters() if p.requires_grad}
            self.net.load_state_dict(weights,strict=False)
            self.model.mode = 'off'

    def session(self,policy,initial):
        if self.task!='general':
            raise ValueError('World memory requires general mode')
        return Session(self,policy,initial)

    def predict(self,pairs,actions=None):
        if actions is None:
            return super().predict(pairs)
        if self.task!='general':
            raise ValueError('Prism requires general mode')
        from experiments.ray_v124 import rollout
        from experiments.ray125_data import encode
        from experiments.ray_v123 import pool
        a = torch.as_tensor(actions,dtype=torch.long)
        if a.ndim!=2 or len(a)!=len(pairs) or not 1<=a.size(1)<=5 or a.min()<0 or a.max()>3:
            raise ValueError('Expected one to five actions per world')
        with torch.inference_mode():
            batch = [torch.tensor(t) for t in encode(self.tok,pairs)]
            ids = torch.nn.utils.rnn.pad_sequence(batch,batch_first=True)
            h = pool(self.net,ids,torch.tensor([len(t)-1 for t in batch]),'lora')
            return self.model.clf(rollout(self.prism,h,a)).squeeze(-1).sigmoid()


class Session:
    def __init__(self,ray,policy,initial):
        self.ray,self.policy = ray,policy
        self.world = World(ray.writer,list(initial),list(initial.values()))

    def update(self,command):
        return self.world.apply(command)

    def context(self):
        return self.policy.rstrip()+' '+' '.join(f'{k}: '+('present.' if v else 'absent.')
                                                for k,v in self.world.snapshot().items())

    def ask(self,question):
        return self.ray.predict([(self.context(),question)]).item()

    def forecast(self,question,actions):
        if len(self.world.names)!=4:
            raise ValueError('Prism expects four objects')
        return self.ray.predict([(self.context(),question)],[actions])[0].tolist()


def audit():
    torch.set_num_threads(4)
    rows = json.loads((ROOT/'local.json').read_text())
    logits = json.loads((OUT/'specialist.json').read_text())
    result = {}
    for task in TASKS:
        model = Nova(task)
        pairs = [(d,q) for d,q,y in rows[task][:16]]
        pred = model.predict(pairs).flatten()
        result[task] = int(((pred>.5)==(torch.tensor(logits[task][:16])>0)).sum())
        del model
    print(result,flush=True)
    (OUT/'audit.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    audit()
