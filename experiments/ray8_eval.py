"""Matched Ray comparison. Preserve the v0.10 candidate order and input windows."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import log, log2
from pathlib import Path
import re
import sys
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
import torch

from brizolite.cli import ask
from brizolite.v3 import NanoV3
from brizolite.language65 import examples
from brizolite.transfer66 import examples as transfer
from experiments.v8 import Ray, CKPT, ROOT, SEEDS

DATA = Path("runs/prism10")


def retrieval(archive):
    with ZipFile(archive) as z:
        def rows(name):
            return map(json.loads,z.read("scifact/"+name+".jsonl").splitlines())
        docs = {r["_id"]:r["title"]+" "+r["text"] for r in rows("corpus")}
        queries = {r["_id"]:r["text"] for r in rows("queries")}
        rel = defaultdict(set)
        for line in z.read("scifact/qrels/test.tsv").decode().splitlines()[1:]:
            q,d,y = line.split()
            if int(y)>0:
                rel[q].add(d)
    terms = lambda text: re.findall(r"\w+",text.lower())
    words = {d:Counter(terms(s)) for d,s in docs.items()}
    avg = sum(w.total() for w in words.values())/len(words)
    index = defaultdict(list)
    for d,w in words.items():
        factor = 1.2*(.25+.75*w.total()/avg)
        for k,f in w.items():
            index[k].append((d,f*2.2/(f+factor)))
    for q,gold in rel.items():
        scores = Counter()
        for term in sorted(set(terms(queries[q]))):
            postings = index[term]
            idf = log((len(words)+1)/(len(postings)+.5))
            for d,tf in postings:
                scores[d] += idf*tf
        top = [d for d,_ in scores.most_common(10)]
        yield [(docs[d],"Is this relevant to the claim: "+queries[q]) for d in top], [d in gold for d in top],len(gold)


def ndcg(matches,n):
    return sum(int(y)/log2(i+2) for i,y in enumerate(matches))/sum(1/log2(i+2) for i in range(min(n,10)))


def binary(probs,y):
    correct = (probs>=.5)==y
    confidence = np.maximum(probs,1-probs)
    bins = np.minimum((confidence*10).astype(int),9)
    ece = sum(abs((correct-confidence)[bins==i].sum()) for i in range(10))/len(y)
    return dict(accuracy=float(correct.mean()),balanced=float((correct[y].mean()+correct[~y].mean())/2),
                brier=float(np.mean((probs-y)**2)),ece=float(ece),confidence=float(confidence.mean()),
                nll=float(-np.log(np.clip(np.where(y,probs,1-probs),1e-8,1)).mean()))


def intervals(a,b,paired=False):
    diffs = np.mean(np.array(a,dtype=float)-np.array(b,dtype=float),axis=0)
    if paired:
        diffs = diffs.reshape(-1,2).mean(1)
    rng = np.random.default_rng(17)
    sampled = np.concatenate([diffs[rng.integers(len(diffs),size=(100,len(diffs)))].mean(1) for _ in range(50)])
    return [float(diffs.mean()),*np.quantile(sampled,[.025,.975]).tolist()]


def legacy(model,doc,question):
    tok = model.tokenizer
    def clip(s,n):
        return tok.decode(tok(s,add_special_tokens=False).input_ids[:n])
    return ask(model,clip(doc,72),clip(question,37),[])["scores"]["Yes"]


def run(version):
    torch.set_num_threads(1)
    data = (DATA/"boolq.jsonl").read_bytes()
    archive = DATA/"scifact.zip"
    reference = json.loads(Path("checkpoints/prism-v0.10/ray.json").read_text())
    assert sha256(data).hexdigest()==reference["boolq_digest"]
    assert sha256(archive.read_bytes()).hexdigest()==reference["scifact_digest"]
    questions = [json.loads(line) for line in data.splitlines()]
    pairs = [(r["passage"],r["question"]+"?") for r in questions]
    y = np.array([r["label"] for r in questions],dtype=bool)
    candidates = list(retrieval(archive))
    base = [ndcg(matches,n) for _,matches,n in candidates]
    result = dict(majority=float(y.mean()),bm25=float(np.mean(base)),seeds={})
    raw = defaultdict(list)
    for seed in SEEDS:
        if version=="v65":
            model = NanoV3("joint",".ettin").restore(Path(f"checkpoints/nano-v6.5/semantic/joint-{seed}.safetensors"))
            def score(rows,task="classification"):
                return np.array([legacy(model,*r) for r in rows])
        else:
            model = Ray().restore(seed)
            def score(rows,task="classification"):
                return np.array([p for i in range(0,len(rows),32)
                                 for p in model.score(*map(list,zip(*rows[i:i+32])),task)])
        probs = score(pairs)
        raw["boolq"].append(((probs>=.5)==y).tolist())
        stats = binary(probs,y)
        scores = iter(score([row for rows,_,_ in candidates for row in rows],"ranking"))
        ranks = [ndcg([flag for _,flag in sorted([(next(scores),m) for m in matches],
                     key=lambda x:-x[0])],n) for _,matches,n in candidates]
        stats["ndcg10"] = float(np.mean(ranks))
        raw["ndcg10"].append(ranks)
        for key,rows in [("retention",list(examples("test"))),("new_rules",list(transfer(True)))]:
            pred = score([(r["state"],r["questions"]["logic"]["instructions"]) for r in rows])>=.5
            ok = pred==np.array([r["gold"]["logic"]=="true" for r in rows])
            raw[key].append(ok.tolist())
            stats[key] = dict(n=len(rows),accuracy=float(ok.mean()),both=float(ok.reshape(-1,2).all(1).mean()),
                              flip=float((pred[::2]!=pred[1::2]).mean()))
        times = []
        for i,pair in enumerate(pairs[:276]):
            start = perf_counter_ns()
            score([pair])
            if i>=20:
                times.append((perf_counter_ns()-start)/1e6)
        stats["milliseconds"] = np.percentile(times,[50,95]).tolist()
        result["seeds"][str(seed)] = stats
        print(version,seed,stats,flush=True)
    (ROOT/f"{version}.json").write_text(json.dumps(raw))
    (CKPT/f"{version}.json").write_text(json.dumps(result,indent=2)+"\n")
    if version=="v8":
        old = json.loads((ROOT/"v65.json").read_text())
        delta = {k:intervals(v,old[k],k in ("new_rules","retention")) for k,v in raw.items()}
        delta["vs_bm25"] = intervals(raw["ndcg10"],[base]*3)
        (CKPT/"paired.json").write_text(json.dumps(delta,indent=2)+"\n")


if __name__=="__main__":
    run("v65" if "--baseline" in sys.argv else "v8")
