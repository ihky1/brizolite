"""Small hand-written probe of the rewrite checker outside the template grammar."""
from experiments.ray153_features import fidelity
from experiments.ray_v153 import checker,torch,load_file,json
from experiments.ray153_data import OUT

EXAMPLES = [
    ('Who arrived first?','Ada','Ada was the first to arrive.','Ada arrived last.'),
    ('Who received the keys from Kim?','Lin','Kim gave the keys to Lin.','Lin gave the keys to Kim.'),
    ('Who failed to attend?','Bo','Bo was absent.','Bo attended.'),
    ('Who was not late?','Kai','Kai arrived on time.','Kai was late.'),
    ('Who warned Maya?','Sue','Maya was warned by Sue.','Maya warned Sue.'),
    ('Who is younger than Dan?','Ben','Dan is older than Ben.','Dan is younger than Ben.'),
    ('Who bought a bike?','Rae','Rae purchased a bicycle.','Rae sold a bike.'),
    ('Who was allowed in?','Ivy','Ivy had permission to enter.','Ivy was kept outside.'),
    ('Is it compulsory?','No','It is optional.','It is compulsory.'),
    ('Is the shop closed?','Yes','The shop is closed.','The shop is open.'),
    ('Did Tom leave before Jan?','Yes','Jan left after Tom.','Jan left before Tom.'),
    ('Who prevented a delay?','Sol','Sol kept a delay from happening.','Sol caused a delay.'),
]


@torch.no_grad()
def audit():
    model = checker()
    model.load_state_dict(load_file(OUT/'fidelity.safetensors'))
    x = torch.tensor([fidelity(q,a,c) for q,a,s,t in EXAMPLES for c in (s,t)],dtype=torch.float32)
    p = model(x).view(-1,2).sigmoid()
    result = dict(valid_accepted=int((p[:,0]>=.5).sum()),invalid_accepted=int((p[:,1]>=.5).sum()),
                  positive_ranked_higher=int((p[:,0]>p[:,1]).sum()),pairs=len(EXAMPLES),p=p.tolist())
    (OUT/'audit.json').write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k!='p'})




@torch.no_grad()
def routing_audit():
    from experiments.ray153_data import ROOT,read,Counter
    from experiments.ray153_predict import selector,decide,encode,ROUTES,np
    questions = dict(subject='Does this sentence express a subjective view?',
                     tweet='Does this post use irony?',
                     bbc='What is the main topic of this article?',
                     hella='What is the most plausible continuation of this passage?')
    matrix = np.asarray(read(OUT.parent/'ray-v15.2/templates.json'))
    semantic,router = checker(),selector()
    semantic.load_state_dict(load_file(OUT/'fidelity.safetensors'))
    router.load_state_dict(load_file(OUT/'selector.safetensors'))
    def method(d,q,o):
        _,k,c,x = encode(d,q,o,matrix)
        return decide(torch.tensor(x,dtype=torch.float32),torch.tensor(c,dtype=torch.float32),k,semantic,router)
    chosen = read(OUT/'predictions.json')['selected']
    results = {}
    for i,(task,d,q,o,y) in enumerate(read(ROOT/'external.json')):
        r = method(d,q,o)
        assert r==chosen[i]
        alt = method(d,questions[task],o)
        item = results.setdefault(task,dict(original=Counter(),alternate=Counter(),changes=0))
        item['original'][ROUTES[r]]+=1
        item['alternate'][ROUTES[alt]]+=1
        item['changes']+=int(r!=alt)
    print(results)
    (OUT/'routing_audit.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    audit()
    routing_audit()
