"""Decode the local permutation only after all blind predictions exist."""
import json
from hashlib import sha256
import numpy as np
from experiments.ray125_eval import read,panel,paired,stats,metric
from experiments.ray125_data import ROOT as OLD,OUT as PREV,prompts
from experiments.ray124_data import trajectories
from experiments.ray126_data import ROOT,OUT,TASKS,memory

MODES = ('hard','mix','confidence','supervised','distilled')


def restore():
    index = read(ROOT/'order.json')
    order = np.asarray(index['order'])
    assert np.array_equal(np.sort(order),np.arange(3200))
    p = read(OUT/'predictions.json')
    return {k:np.asarray(v)[np.argsort(order)] for k,v in p.items() if k!='language'},np.asarray(index['keep'])


def main():
    p,keep = restore()
    rows = read(OLD/'local.json')
    jev = read(PREV/'jev.json')
    assert jev['digest']==sha256(json.dumps(prompts()).encode()).hexdigest()
    y = np.array([v for t in TASKS[:4] for d,q,v in rows[t]])
    task = np.repeat(np.arange(4),160)
    truth = np.array([v[3][1:] for v in trajectories(True)])
    manual = np.concatenate([p[t][i*160:(i+1)*160] for i,t in enumerate(TASKS[:4])])
    archived = read(PREV/'specialist.json')
    prior = np.concatenate([np.asarray(archived[t]) for t in TASKS[:4]])
    report,hits = {},{}
    for name,v in dict(jev=np.array(jev['p']),manual=manual,general=p['general'][:640],**{k:p[k][:640] for k in MODES}).items():
        report[name],hits[name] = panel(dict(zip(TASKS[:4],np.split(v,4))),rows)
        report[name]['correct'] = int(((v>.5)==y).sum())
        if name in MODES:
            r = report[name]
            r['rewrite'] = float(((p[name][640:1280][keep]>.5)==y[keep]).mean())
            r['same_subset'] = float(((v[keep]>.5)==y[keep]).mean())
            r['rewrite_by_task'] = [float(((p[name][640:1280][keep&(task==i)]>.5)==y[keep&(task==i)]).mean()) for i in range(4)]
            r['inventory'] = metric(p[name][1280:1920],truth)
            for k,start in [('transfer',1920),('fresh',2560)]:
                r[k] = stats(p[name][start:start+640])
                r[k].pop('scores')
    for name,r in report.items():
        r['effects'] = {ref:paired(hits[name],hits[ref]) for ref in report if ref!=name}
        print(name,r['correct'],r.get('rewrite'))
    selected = p['routes'].argmax(1)
    report['routing'] = dict(manual_agreement=int(((manual>.5)==(prior>0)).sum()),
        correct=int((selected[:640]==task).sum()),rewrite_n=int(keep.sum()),
        rewrite_correct=int((selected[640:1280][keep]==task[keep]).sum()),
        confusion=[np.bincount(selected[160*i:160*(i+1)],minlength=5).tolist() for i in range(4)],
        general=[int((selected[i:i+640]==4).sum()) for i in (1280,1920,2560)],
        general_accuracy=[float(((p['general'][1280:1920]>.5)==truth.flatten()).mean())]+
                         [stats(p['general'][i:i+640])['accuracy'] for i in (1920,2560)],
        extra=int(p['extra'][:640].sum()))
    manual_rewrite = np.concatenate([p[t][640+i*160:640+(i+1)*160] for i,t in enumerate(TASKS[:4])])
    hit = (manual_rewrite>.5)==y
    assigned = selected[640:1280]
    report['routing']['manual_rewrite_correct'] = int(hit[keep].sum())
    report['routing']['rewrite_confusion'] = [np.bincount(assigned[keep&(task==i)],minlength=5).tolist() for i in range(4)]
    report['routing']['misroute_confidence'] = float(p['routes'][640:1280][keep&(assigned!=task)].max(1).mean())
    report['routing']['hard_rewrite_correct'] = int(((p['hard'][640:1280][keep]>.5)==y[keep]).sum())
    lang = np.asarray(read(OUT/'predictions.json')['language'])
    gold = np.array([y for d,q,y in memory(True)])
    labels = lang.argmax(1)
    report['language'] = dict(n=len(gold),correct=int((labels==gold).sum()),
        confusion=[np.bincount(labels[gold==i],minlength=3).tolist() for i in range(3)],
        both_initial_states=float(np.mean([np.where(labels==2,x,labels)==np.where(gold==2,x,gold) for x in (0,1)])))
    (OUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
