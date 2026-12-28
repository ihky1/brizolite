"""One offline evaluation path for all three arms. No Prism inference."""
import json
import sys

import numpy as np
import torch

from experiments.ray81_eval import DATA, binary, examples, transfer, retrieval, ndcg, validation
from experiments.ray81_retention import binary_input, groups, lights, paired, quartets, generate
from experiments.ray82_data import ROOT, SCONE, action_text, volumes, legal, encode, WIDTH
from experiments.v82 import Preserved, Generalist, CKPT, SEEDS, ARMS

SKILLS = ("transfer","reword","quartets","compound","tables","objects")


def legacy():
    panels = dict(transfer=paired("transfer"),reword=paired("reword"),
                  negation=(r for group in quartets(True) for r in group),
                  lamps=lights("pairs"),domains=generate("transfer"),
                  objects=(r for group in groups(True) for r in group))
    for name,rows in panels.items():
        yield name,tuple(zip(*(binary_input(r) for r in rows)))
    for name,rows in (("language",examples("test")),("new_rules",transfer(True))):
        yield name,tuple(zip(*(((r["state"],r["questions"]["logic"]["instructions"]),
                               r["gold"]["logic"]=="true") for r in rows)))


def alchemy():
    for scene in json.loads((SCONE/"test.json").read_text()):
        state = volumes(scene["initial_env"])
        u = scene["utterances"][0]
        rows = []
        for act,nxt in legal(state):
            doc,candidate = action_text(state,act)
            rows.append(((doc,u["instruction"]+" "+candidate),nxt==volumes(u["after_env"])))
        yield tuple(zip(*rows))


@torch.inference_mode()
def score(model,pairs,head=0):
    docs,queries = map(list,zip(*pairs))
    x = torch.from_numpy(encode(model.tok,docs,queries)).long()
    lengths = x.ne(model.tok.pad_token_id).sum(1)
    result = torch.empty(len(x))
    for ids in lengths.argsort().split(64):
        result[ids] = model(x[ids,:int(lengths[ids].max())])[:,head]
    return result


def evaluate(model,sets,actions,targets,candidates,rte,copa):
    scores = {}
    stats = {}
    for key,(inputs,truth) in sets.items():
        logits = score(model,inputs)
        pred = logits.numpy()>=0
        hits = pred==truth
        if key=="boolq":
            stats["calibrated"] = binary((logits/model.temperature).sigmoid().double().numpy(),truth)
            stats["unscaled"] = binary(logits.sigmoid().double().numpy(),truth)
            stats["temperature"] = model.temperature
        elif key in ("language","new_rules","transfer","reword"):
            scores[key+"_both"] = hits.reshape(-1,2).all(1)
            scores[key+"_flip"] = pred[::2]!=pred[1::2]
            hits = hits.reshape(-1,2).mean(1)
        elif key=="lamps":
            scores["compound"] = hits.reshape(-1,4)[:,2:].mean(1)
            hits = hits.reshape(-1,4).mean(1)
        elif key=="domains":
            scores["tables"] = hits.reshape(-1,4,8).all(1).mean(1)
            hits = hits.reshape(-1,32).mean(1)
        elif key=="objects":
            hits = hits.reshape(-1,16).mean(1)
        elif key=="negation":
            scores["quartets"] = hits.reshape(-1,4).all(1)
            hits = hits.reshape(-1,4).mean(1)
        scores[key] = hits
    values = score(model,actions,3).sigmoid().split([len(t) for t in targets])
    scores["alchemy"] = np.array([t[int(v.argmax())] for t,v in zip(targets,values,strict=True)])
    ranks = score(model,[p for group,_,_ in candidates for p in group],1).sigmoid()
    scores["ndcg10"] = np.array([ndcg([gold[i] for i in v.argsort(descending=True,stable=True)],n)
            for v,(_,gold,n) in zip(ranks.split([len(g) for g,_,_ in candidates]),candidates,strict=True)])
    entail = score(model,[(r["premise"],"Does the text imply this? "+r["hypothesis"]) for r in rte])
    scores["rte"] = (entail.numpy()>=0)==[r["label"]=="entailment" for r in rte]
    options = [(r["premise"],"Which is the more likely "+r["question"]+"? Candidate: "+r[k])
               for r in copa for k in ("choice1","choice2")]
    scores["copa"] = score(model,options,2).sigmoid().reshape(-1,2).argmax(1).numpy()==[r["label"] for r in copa]
    stats.update({k:float(v.mean()) for k,v in scores.items()})
    stats["macro"] = float(np.mean([stats[k] for k in SKILLS]))
    return stats,{k:v.tolist() for k,v in scores.items()}


def run(arms):
    torch.set_num_threads(4)
    CKPT.mkdir(exist_ok=True)
    rows = [json.loads(x) for x in (DATA/"boolq.jsonl").read_text().splitlines()]
    sets = dict(legacy())
    sets["boolq"] = ([(r["passage"],r["question"]+"?") for r in rows],np.array([r["label"] for r in rows],bool))
    pools,targets = zip(*alchemy())
    actions = [p for pool in pools for p in pool]
    assert len(targets)==899 and all(any(t) for t in targets)
    candidates = list(retrieval(DATA/"scifact.zip"))
    rte,copa = validation("RTE"),validation("COPA")
    for arm in arms:
        raw = []
        report = dict(seeds={},bm25=float(np.mean([ndcg(g,n) for _,g,n in candidates])),
                      candidates=len(actions),unhandled=sum(not any(t) for t in targets))
        for seed in SEEDS:
            model = Generalist().restore(seed) if arm=="v81" else Preserved().restore(seed,arm)
            stats,hits = evaluate(model,sets,actions,targets,candidates,rte,copa)
            report["seeds"][seed] = stats
            report["groups"] = {k:len(v) for k,v in hits.items()}
            raw.append(hits)
            print(arm,seed,stats["macro"],stats["alchemy"],stats["boolq"],flush=True)
        (ROOT/f"{arm}.json").write_text(json.dumps(raw))
        (CKPT/f"{arm}.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    run(sys.argv[1:] or ("v81",*ARMS))
