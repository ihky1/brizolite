"""Exploratory ranking test without threshold fitting or additional inference."""
from experiments.ray145_data import ROOT, OUT, read, np, json
from experiments.ray144_eval import softmax


def main():
    cases = read(ROOT/'external.json')
    z = read(OUT/'predictions.json')
    models = {k:[softmax(np.asarray(row[:2])) for row in z[k]['raw'][:320]] for k in z}
    models['calibrated'] = [softmax(np.asarray(row[:2])) for row in z['nova145']['calibrated'][:320]]
    models['jev'] = read(OUT/'jev.json')['p']
    report = {}
    for task in ('wic','mrpc'):
        report[task] = {}
        for name,p in models.items():
            items = [(p[i][opts.index('Yes')],opts[y]=='Yes') for i,(k,d,q,opts,y) in enumerate(cases) if k==task]
            pos,neg = [np.array([s for s,gold in items if gold==value]) for value in (True,False)]
            assert len(pos)==len(neg)==40
            delta = pos[:,None]-neg
            report[task][name] = dict(auc=float((delta>0).mean()+.5*(delta==0).mean()),
                mean_positive=float(pos.mean()),mean_negative=float(neg.mean()))
    (OUT/'diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    main()
