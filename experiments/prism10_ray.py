"""Separate usability probes for the shipped Ray CLI, no parameter updates."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import log, log2
from pathlib import Path
import re
from zipfile import ZipFile

import torch
from brizolite.cli import assets, ask
from brizolite.v3 import NanoV3


def main():
    torch.set_num_threads(1)
    root = Path("runs/prism10")
    base,weights = assets("6.5",True)
    model = NanoV3("joint",str(base)).restore(weights)
    def score(doc, question):
        tok = model.tokenizer
        def clip(s,n):
            return tok.decode(tok(s,add_special_tokens=False).input_ids[:n])
        return ask(model,clip(doc,72),clip(question,37),[])["scores"]["Yes"]

    data = (root/"boolq.jsonl").read_bytes()
    archive = root/"scifact.zip"
    report = dict(boolq_digest=sha256(data).hexdigest(),scifact_digest=sha256(archive.read_bytes()).hexdigest())
    yes = correct = tp = 0
    for n,line in enumerate(data.splitlines(),1):
        r = json.loads(line)
        pred = score(r["passage"],r["question"]+"?") >= .5
        yes += r["label"]
        correct += pred == r["label"]
        tp += pred and r["label"]
    report["boolq"] = dict(n=n, accuracy=correct/n, majority=yes/n,
                           balanced=(tp/yes+(correct-tp)/(n-yes))/2)
    print(report,flush=True)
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
    totals = Counter()
    for q,gold in rel.items():
        scores = Counter()
        for term in sorted(set(terms(queries[q]))):
            postings = index[term]
            idf = log((len(words)+1)/(len(postings)+.5))
            for d,tf in postings:
                scores[d] += idf*tf
        top = [d for d,_ in scores.most_common(10)]
        reranked = sorted(top,key=lambda d:score(docs[d],"Is this relevant to the claim: "+queries[q]),reverse=True)
        for key,order in [("bm25",top),("ray",reranked)]:
            dcg = sum(1/log2(i+2) for i,d in enumerate(order) if d in gold)
            totals[key] += dcg/sum(1/log2(i+2) for i in range(min(10,len(gold))))
    report["scifact_ndcg10"] = dict(n=len(rel),**{k:v/len(rel) for k,v in totals.items()})
    print(report)
    Path("runs/prism10/ray-corrected.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
