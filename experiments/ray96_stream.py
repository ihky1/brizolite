"""Local train-only decision adapter. Audit licensing and evaluation overlap before use."""
from hashlib import sha256
from pathlib import Path
import json
import pyarrow.parquet as pq

ROOT = Path("runs/ray96/train")


def convert(repo,r,classes):
    if repo=="google/boolq":
        return r["passage"],r["question"],["No","Yes"],int(r["answer"])
    if repo=="stanfordnlp/snli":
        return r["premise"],r["hypothesis"],classes,r["label"]
    if repo=="jinaai/negation-dataset":
        return r["anchor"],"Which statement follows?",[r["entailment"],r["negative"]],0
    if "choices" in r and r["answerKey"] in r["choices"]["label"]:
        return r.get("para",""),r["question"],r["choices"]["text"],r["choices"]["label"].index(r["answerKey"])
    if repo=="tasksource/bigbench":
        scores = r.get("multiple_choice_scores") or []
        if scores and scores.count(max(scores))==1 and max(scores)>0:
            return "",r["inputs"],r["multiple_choice_targets"],scores.index(max(scores))
    if repo=="rajpurkar/squad_v2":
        return r["context"],"Can this question be answered from the passage? "+r["question"],["No","Yes"],int(bool(r["answers"]["text"]))
    if repo=="google-research-datasets/go_emotions" and len(r["labels"])==1:
        return r["text"],"Which emotion is expressed?",classes,r["labels"][0]
    if repo in ("PolyAI/banking77","zeroshot/twitter-financial-news-sentiment","mteb/amazon_counterfactual"):
        return r["text"],"Which label fits this text?",classes,r["label"]


def stream(source):
    for f in source["files"]:
        path = ROOT/f["local"]
        if sha256(path.read_bytes()).hexdigest()!=f["sha256"]:
            raise ValueError("Check file revision")
        reader = pq.ParquetFile(path)
        features = json.loads((reader.schema_arrow.metadata or {}).get(b"huggingface",b"{}")).get("info",{}).get("features",{})
        label = features.get("label",features.get("labels",{}))
        classes = label.get("feature",label).get("names",[])
        for batch in reader.iter_batches(512):
            for row in batch.to_pylist():
                item = convert(source["repo"],row,classes)
                if not item:
                    continue
                context,question,options,index = item
                if not options or not 2<=len(options)<=100 or not 0<=index<len(options):
                    continue
                if not question or any(not v or not v.strip() for v in options):
                    continue
                if len({v.strip().lower() for v in options})!=len(options):
                    continue
                if source["repo"]=="jinaai/negation-dataset" and sha256(context.encode()).digest()[0]%2:
                    options,index = options[::-1],1
                yield dict(context=context,question=question,options=options,index=index,
                           source=source["repo"],config=source["config"])


if __name__=="__main__":
    from collections import Counter
    report = []
    for name in ("RAY_TRAIN","RAY_TASKS"):
        for source in json.loads(Path("docs",name+".json").read_text()):
            labels = Counter(row["index"] for row in stream(source))
            report.append(dict(repo=source["repo"],config=source["config"],rows=source["rows"],
                               usable=sum(labels.values()),answer_positions_seen=len(labels)))
    Path("docs/RAY_STREAM.json").write_text(json.dumps(report,indent=2)+"\n")
    print(len(report),sum(x["rows"] for x in report),sum(x["usable"] for x in report if x["answer_positions_seen"]>1))
