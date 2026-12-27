"""Average every label reversal and seed before bootstrapping by query within family."""
import json
from pathlib import Path
import numpy as np
from brizolite.episodes import GRID,HELD,TRAIN,evaluation

OUT = Path("runs/v7")


def numeric(episodes):
    # A non-neural control uses the same three scalar coordinates, with a bias.
    x = (np.array(GRID,dtype=float)-5)/3
    x = np.column_stack([x,np.ones(len(x))])
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    records = x[np.array([e[1] for e in episodes])]
    s,q = records[:,:-1],records[:,-1:]
    labels = 2*np.array([e[2][:-1] for e in episodes])-1
    alpha = np.linalg.solve(s@s.transpose(0,2,1)+.08*np.eye(8),labels[...,None])
    return (q@s.transpose(0,2,1)@alpha).flatten()>0


def main():
    report = json.loads((OUT/"results.json").read_text())
    episodes = list(evaluation())+list(evaluation(True))
    target = np.array([e[2][-1] for e in episodes])
    runs = list(report["runs"].values())
    predictions = {"v6.6":np.array([r["v66"] for r in runs]),"numeric":numeric(episodes)[None],
                   "initial":np.array([r["initial"]["8"] for r in runs])}
    for key in ("2","4","8","shuffled"):
        predictions[key] = np.array([r["trained"][key] for r in runs])
    rows = {k:(p==target).reshape(len(p),10,80,2) for k,p in predictions.items()}
    print("| Правило | v6.6, 8 | Числа, 8 | До навчання, 8 | v7, 2 | v7, 4 | v7, 8 | Перемішані, 8 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for label,idx in [("Нові правила",slice(0,4)),("Знайомі правила",slice(4,10)),*zip(HELD+TRAIN,range(10))]:
        print("|",label,"|"," | ".join(f"{100*hit[:,idx].mean():.2f}" for hit in rows.values()),"|")
    for part in (slice(0,4),slice(4,10)):
        print("\n", "Нові правила" if part.start==0 else "Знайомі правила")
        for other in ("v6.6","numeric","initial","shuffled"):
            d = (rows["8"][:,part].mean((0,3))-rows[other][:,part].mean((0,3)))*100
            rng = np.random.default_rng(7)
            boot = np.mean([rng.choice(r,(5000,len(r))).mean(1) for r in d],axis=0)
            lo,hi = np.quantile(boot,[.025,.975])
            print(f"\n- Проти {other} {d.mean():+.2f} в.п. [{lo:+.2f}, {hi:+.2f}]")
        for k in ("v6.6","8"):
            print(f"\n- Правильні обидві полярності ({k}) {100*rows[k][:,part].all(-1).mean():.2f}%")
        print("\n- v7 за seed 17/29/43", [round(float(h.mean()*100),2) for h in rows["8"][:,part]])


if __name__=="__main__":
    main()
