"""Ettin specialist, full local path including text handling and Prism, seed 17."""
from time import perf_counter
import platform
from experiments.ray184_predict import OUT, load, torch, np, json
from experiments.ray181_data import triples
from experiments.ray183_data import challenge, fresh
from experiments.ray184_data import fixtures, unseen


def run():
    torch.set_num_threads(1)
    start = perf_counter()
    predict = load('.ettin')
    cold = perf_counter()-start
    cases = list(triples())+list(challenge())+list(fresh())+list(fixtures())+list(unseen())
    def one(j):
        (kind,state,q,opts,y),truth,_ = cases[j]
        if j<720:
            opts = [s.split(': ',1)[1] for s in opts]
        return predict(kind,state,q,opts)
    for i in range(4):
        one(3*i)
    timing = []
    actual = []
    for i in range(len(cases)):
        start = perf_counter()
        v = one(i)
        dt = perf_counter()-start
        if i%3==0 and i<120:
            timing.append(dt*1000)
        actual.append(v.get('index',-1))
    archive = json.loads((OUT/'predictions.json').read_text())['ettin-17']
    result = dict(device=platform.machine(),torch=str(torch.__version__),threads=1,load_s=cold,
                  warmup=4,ms=np.percentile(timing,[50,95]).tolist(),samples=timing)
    for label,s in [('world',slice(720)),('payment',slice(720,1200)),('fresh',slice(1200,1920)),('robust',slice(1920,2400)),('unseen',slice(2400,None))]:
        a = np.array(actual[s])
        result[label] = dict(n=len(a),unhandled=int(sum(a<0)),
            agreement=np.mean(a==archive[label]['predictions']),
            correct=int(sum(a==[r[-1] for r,g,h in cases[s]])))
    assert all(result[label]["agreement"]==1 for label in ("world","payment","fresh","robust","unseen"))
    (OUT/'cpu.json').write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k!='samples'})


if __name__=='__main__':
    run()
