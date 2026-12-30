"""Post hoc CPU comparison of two existing contracts on the same weights."""
from experiments.ray143_predict import Decision
from experiments.ray143_data import ROOT, OUT, read, json, np
from experiments.ray14_predict import encode, candidates, LIMIT, torch, pool


@torch.inference_mode()
def run(ray,rows):
    tokens = encode(ray.tok,rows)
    assert max(map(len,tokens))<LIMIT
    result = np.zeros(len(rows))
    for ids in np.array_split(np.argsort(list(map(len,tokens))),len(rows)//8):
        batch = [tokens[i] for i in ids]
        size = len(batch[-1])
        x = torch.tensor([r+[0]*(size-len(r)) for r in batch])
        last = torch.tensor([len(r)-1 for r in batch])
        result[ids] = ray.clf(pool(ray.net,x,last,'lora')).flatten().numpy()
    return result


def main():
    torch.set_num_threads(4)
    ray = Decision()
    cases = [r for r in read(ROOT/'external.json') if r[0] in ('wic','mrpc')]
    gold = np.array([opts[y]=='Yes' for t,d,q,opts,y in cases])
    direct = run(ray,[(d,q) for t,d,q,opts,y in cases])
    named = run(ray,[p for t,d,q,opts,y in cases for p in candidates(d,q,opts)]).reshape(-1,2)
    named_hit = named.argmax(1)==np.array([y for t,d,q,opts,y in cases])
    report = {}
    for task in ('wic','mrpc'):
        ids = np.array([t==task for t,*rest in cases])
        report[task] = {}
        for mode,hit in [('binary',(direct>0)==gold),('choice',named_hit)]:
            report[task][mode] = dict(correct=int(hit[ids].sum()),yes=int((hit[ids]==gold[ids]).sum()),
                true_positive=int(hit[ids & gold].sum()),true_negative=int(hit[ids & ~gold].sum()))
    print(report)
    (OUT/'diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
