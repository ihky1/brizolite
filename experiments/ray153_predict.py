"""One-route research inference with no prediction-dependent fallback."""
from experiments.ray15_predict import Decision,torch,Path,json,load_file,direct,compatibility
from experiments.ray153_features import encode,np
from experiments.ray_v153 import checker,selector,decide,ROUTES


class Routing(Decision):
    def __init__(self,base='runs/ray12/base',folder='checkpoints/ray-v15.3',device='cpu'):
        super().__init__(base,device=device)
        folder = Path(folder)
        self.matrix = np.asarray(json.loads((folder.parent/'ray-v15.2/templates.json').read_text()))
        self.temp = json.loads((folder/'training.json').read_text())['temp']['routed']
        self.semantic = checker()
        self.router = selector()
        for model,name in [(self.semantic,'fidelity'),(self.router,'selector')]:
            model.load_state_dict(load_file(folder/f'{name}.safetensors'))
            model.eval()

    def prepare(self,context,criterion,options):
        if (not 2<=len(options)<=6 or any(not o.strip() for o in options)
                or len({o.strip().casefold() for o in options})!=len(options)):
            raise ValueError('Expected two to six distinct options')
        claims,k,c,x = encode(context,criterion,options,self.matrix)
        r = decide(torch.tensor(x,dtype=torch.float32),torch.tensor(c,dtype=torch.float32),
                   k,self.semantic,self.router)
        if r==0:
            prompts = [direct(context,criterion,options)]
        elif r==1:
            prompts = [compatibility(context,criterion,o) for o in options]
        else:
            prompts = claims
        return ROUTES[r],prompts

    def choose(self,context,criterion,options,mode='routed'):
        if mode!='routed':
            return super().choose(context,criterion,options,mode)
        name,prompts = self.prepare(context,criterion,options)
        logits = self._scores(prompts,'direct' if name=='direct' else 'compat')[:len(options)]
        return (logits/self.temp).softmax(0).tolist()
